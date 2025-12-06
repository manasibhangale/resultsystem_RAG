# app.py
import os
import re
import json
import pdfplumber
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
import numpy as np
from rapidfuzz import process, fuzz

# Try faiss; if unavailable, use sklearn NearestNeighbors
USE_FAISS = True
try:
    import faiss
except Exception:
    USE_FAISS = False
    from sklearn.neighbors import NearestNeighbors

PDF_PATH = "completegradesheet.pdf"   # change if your file name is different
EMBED_MODEL = "all-MiniLM-L6-v2"      # small & fast
TOP_K = 5

def extract_rows_from_pdf(pdf_path):
    rows = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            # prefer table extraction
            try:
                tables = page.extract_tables()
            except Exception:
                tables = []
            if tables:
                for table in tables:
                    for r in table:
                        # convert None -> ""
                        rows.append([ (c or "").strip() for c in r ])
            else:
                # fallback: use page.extract_text and parse lines
                txt = page.extract_text() or ""
                for ln in txt.splitlines():
                    ln = ln.strip()
                    if ln:
                        # split by 2+ spaces as heuristic
                        cols = re.split(r'\s{2,}', ln)
                        rows.append([c.strip() for c in cols if c.strip() != ""])
    return rows

def rows_to_dataframe(rows):
    if not rows:
        return pd.DataFrame()

    # Find a candidate header row (look for PRN/NAME/SGPA)
    header_idx = None
    for i in range(min(6, len(rows))):
        joined = " ".join(rows[i]).upper()
        if "PRN" in joined or "NAME" in joined or "SGPA" in joined:
            header_idx = i
            break

    if header_idx is not None:
        header = rows[header_idx]
        data_rows = [r for idx,r in enumerate(rows) if idx != header_idx]
        # normalize column names
        colnames = []
        for i,c in enumerate(header):
            if not c or c.strip()=="":
                colnames.append(f"col{i}")
            else:
                cleaned = re.sub(r'\W+', '_', c.strip()).lower()
                colnames.append(cleaned)
    else:
        # guess columns from max row length
        maxc = max(len(r) for r in rows)
        colnames = [f"col{i}" for i in range(maxc)]
        data_rows = rows

    # pad rows and build df
    maxc = len(colnames)
    norm = []
    for r in data_rows:
        rr = r + [""]*(maxc - len(r))
        norm.append(rr[:maxc])
    df = pd.DataFrame(norm, columns=colnames)
    df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)
    return df

def detect_key_columns(df):
    # return names of columns for prn, name, sgpa, cgpa and subject columns list
    cols = list(df.columns)
    prn_col = next((c for c in cols if 'prn' in c.lower()), None)
    name_col = next((c for c in cols if 'name' in c.lower() or 'student' in c.lower()), None)
    sgpa_col = next((c for c in cols if 'sgpa' in c.lower()), None)
    cgpa_col = next((c for c in cols if 'cgpa' in c.lower()), None)

    # subject columns = those that look like subject codes (contain letters+digits) OR not prn/name/sgpa/cgpa
    subject_cols = [c for c in cols if c not in {prn_col, name_col, sgpa_col, cgpa_col}]
    return prn_col, name_col, sgpa_col, cgpa_col, subject_cols

def df_to_records(df):
    prn_col, name_col, sgpa_col, cgpa_col, subject_cols = detect_key_columns(df)
    records = []
    for _, row in df.iterrows():
        rec = {}
        rec['prn'] = row[prn_col] if prn_col in row and pd.notna(row[prn_col]) else ""
        rec['name'] = row[name_col] if name_col in row and pd.notna(row[name_col]) else ""
        rec['sgpa'] = str(row[sgpa_col]).strip() if sgpa_col in row and pd.notna(row[sgpa_col]) else ""
        rec['cgpa'] = str(row[cgpa_col]).strip() if cgpa_col in row and pd.notna(row[cgpa_col]) else ""
        # subjects: preserve column header as subject id and cell as grade/score
        subs = {}
        for c in subject_cols:
            val = row[c] if c in row and pd.notna(row[c]) else ""
            if isinstance(val, str) and val.strip() == "":
                continue
            subs[str(c).strip()] = str(val).strip()
        rec['subjects'] = subs
        records.append(rec)
    return records

# Build semantic index for rows (one vector per student)
class SemanticIndex:
    def __init__(self, model_name=EMBED_MODEL, use_faiss=USE_FAISS):
        self.model = SentenceTransformer(model_name)
        self.use_faiss = use_faiss
        self.embeddings = None
        self.records = []
        self.index = None

    def build(self, records):
        texts = []
        for r in records:
            parts = []
            if r.get('name'): parts.append(f"Name: {r['name']}")
            if r.get('prn'): parts.append(f"PRN: {r['prn']}")
            # subjects summary
            subj_texts = [f"{k}: {v}" for k,v in r.get('subjects', {}).items()]
            if subj_texts: parts.append(" ".join(subj_texts))
            if r.get('sgpa'): parts.append(f"SGPA: {r['sgpa']}")
            if r.get('cgpa'): parts.append(f"CGPA: {r['cgpa']}")
            texts.append(" | ".join(parts))
        embs = self.model.encode(texts).astype('float32')
        self.embeddings = embs
        self.records = records
        if self.use_faiss:
            d = embs.shape[1]
            self.index = faiss.IndexFlatL2(d)
            self.index.add(embs)
        else:
            self.index = NearestNeighbors(metric='cosine').fit(embs)

    def search(self, query, k=TOP_K):
        q_emb = self.model.encode([query]).astype('float32')
        if self.use_faiss:
            D, I = self.index.search(q_emb, k)
            res = []
            for dist, idx in zip(D[0], I[0]):
                if idx < len(self.records):
                    res.append((self.records[idx], float(dist)))
            return res
        else:
            dists, idxs = self.index.kneighbors(q_emb, n_neighbors=min(k, len(self.records)))
            res = []
            for dist, idx in zip(dists[0], idxs[0]):
                res.append((self.records[idx], float(dist)))
            return res

# Structured query helpers
def find_student_by_prn_or_name(q, records):
    q_str = q.strip()
    # try PRN (digits)
    for r in records:
        if r.get('prn') and q_str in r['prn']:
            return r
    # fuzzy name match
    names = [r.get('name','') for r in records]
    match = process.extractOne(q_str, names, scorer=fuzz.token_sort_ratio)
    if match and match[1] >= 60:
        return records[match[2]]
    return None

def answer_structured(query, records):
    q = query.lower().strip()

    # SGPA / CGPA of <name or prn>
    m = re.search(r'(sgpa|cgpa)\s+of\s+(.+)', q)
    if m:
        field = m.group(1).lower()
        target = m.group(2).strip()
        r = find_student_by_prn_or_name(target, records)
        if r:
            return r.get(field, "Not found")
        return "Student not found"

    # grades of <name/prn>
    m = re.search(r'grades\s+(of|for)\s+(.+)', q)
    if m:
        target = m.group(2).strip()
        r = find_student_by_prn_or_name(target, records)
        if r:
            return json.dumps({"prn": r.get('prn'), "name": r.get('name'), "subjects": r.get('subjects'), "sgpa": r.get('sgpa'), "cgpa": r.get('cgpa')}, indent=2)
        return "Student not found"

    # list students with sgpa > x
    m = re.search(r'sgpa\s*(?:>|>=)\s*([0-9.]+)', q)
    if m:
        thr = float(m.group(1))
        out = [f"{r.get('name','')} | PRN: {r.get('prn','')} | SGPA: {r.get('sgpa','')}" for r in records if r.get('sgpa') and _is_number(r.get('sgpa')) and float(r.get('sgpa')) > thr]
        return "\n".join(out) if out else "None found"

    # who got <grade> in <subject_identifier>
    m = re.search(r'who (?:got|scored|obtained)\s+([A-Z]{1,2})\s+in\s+([A-Za-z0-9_\-]+)', q, re.I)
    if m:
        grade = m.group(1).upper()
        subj_kw = m.group(2).upper()
        out = []
        for r in records:
            for subj_col, val in r.get('subjects', {}).items():
                if subj_kw in subj_col.upper() or subj_kw in val.upper():
                    if val.upper() == grade:
                        out.append(f"{r.get('name','')} ({r.get('prn','')})")
        return "\n".join(out) if out else "None found"

    # top k by SGPA
    m = re.search(r'top\s*(\d+)\s*by\s*sgpa', q)
    if m:
        k = int(m.group(1))
        filtered = [r for r in records if r.get('sgpa') and _is_number(r.get('sgpa'))]
        sorted_r = sorted(filtered, key=lambda x: -float(x['sgpa']))[:k]
        return "\n".join([f"{r['name']} | PRN: {r['prn']} | SGPA: {r['sgpa']}" for r in sorted_r])

    return None

def _is_number(s):
    try:
        float(s)
        return True
    except:
        return False

def semantic_fallback(query, sem_index, topk=3):
    hits = sem_index.search(query, k=topk)
    out = []
    for rec, score in hits:
        subj_summary = ", ".join([f"{k}:{v}" for k,v in rec.get('subjects', {}).items()])
        out.append(f"{rec.get('name','')} | PRN: {rec.get('prn','')} | SGPA: {rec.get('sgpa','')} | {subj_summary} | score: {score:.4f}")
    return "\n".join(out)

def main():
    if not Path(PDF_PATH).exists():
        print(f"PDF file not found at {PDF_PATH}. Place the file in the same folder or update PDF_PATH.")
        return

    print("Extracting rows from PDF...")
    rows = extract_rows_from_pdf(PDF_PATH)
    if not rows:
        print("No rows found in PDF. Exiting.")
        return

    print(f"Converted to {len(rows)} rows. Building DataFrame...")
    df = rows_to_dataframe(rows)
    if df.empty:
        print("DataFrame empty after parsing rows. Exiting.")
        return

    print("Columns detected:", df.columns.tolist())
    records = df_to_records(df)
    print(f"Built {len(records)} student records (sample):")
    for r in records[:5]:
        print(" -", r.get('prn'), r.get('name'), "SGPA:", r.get('sgpa'))

    print("Building semantic index (this may download a model the first time)...")
    sem = SemanticIndex()
    sem.build(records)
    print("Index ready. You can ask queries now (type 'exit' to quit). Examples:")
    print(" - SGPA of Manasi")
    print(" - Grades of 2230331425021")
    print(" - list students with sgpa > 7")
    print(" - who got FF in BTBS301")
    print(" - top 3 by sgpa")
    print(" - who has highest sgpa")

    while True:
        q = input("\nQ: ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break

        # Try structured first
        ans = answer_structured(q, records)
        if ans is not None:
            print("\nAnswer (structured):\n", ans)
            continue

        # direct simple patterns (sgpa of <name> quickly)
        m = re.search(r'^(sgpa|cgpa|grades)\s+(of|for)\s+(.+)', q, re.I)
        if m:
            # handled by structured but double-check
            ans = answer_structured(q, records)
            if ans is not None:
                print("\nAnswer (structured):\n", ans)
                continue

        # Semantic fallback
        try:
            out = semantic_fallback(q, sem, topk=3)
            print("\nAnswer (semantic RAG fallback):\n", out)
        except Exception as e:
            print("Error during semantic fallback:", str(e))

if __name__ == "__main__":
    main()
