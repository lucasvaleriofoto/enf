import io, json, math, os, re, unicodedata, urllib.request, zipfile
from datetime import datetime, timezone
import pandas as pd

TARGETS = {
    "Abreu e Lima": {"ibge6":"260005", "population":104527},
    "Cabo de Santo Agostinho": {"ibge6":"260290", "population":219044},
    "Camaragibe": {"ibge6":"260345", "population":156425},
    "Jaboatão dos Guararapes": {"ibge6":"260790", "population":685222},
    "Olinda": {"ibge6":"260960", "population":364087},
    "Paulista": {"ibge6":"261070", "population":367155},
    "Recife": {"ibge6":"261160", "population":1588983},
    "São Lourenço da Mata": {"ibge6":"261370", "population":118719},
}

def norm(s):
    s = "" if s is None else str(s)
    s = unicodedata.normalize("NFKD", s).encode("ascii","ignore").decode("ascii").upper().strip()
    return re.sub(r"\s+", " ", s)

TARGET_BY_NORM = {norm(k): k for k in TARGETS}
TARGET_BY_CODE = {v["ibge6"]: k for k,v in TARGETS.items()}

def download(url):
    print("download", url, flush=True)
    req = urllib.request.Request(url, headers={"User-Agent":"Mozilla/5.0 official-data-refresh/1.0"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()

def read_zip_tables(url):
    raw = download(url)
    z = zipfile.ZipFile(io.BytesIO(raw))
    print("zip files", z.namelist(), flush=True)
    tables=[]
    for name in z.namelist():
        if name.endswith("/"):
            continue
        low=name.lower()
        if not (low.endswith(".csv") or low.endswith(".txt")):
            continue
        b=z.read(name)
        df=None
        for enc in ("utf-8-sig","latin1","cp1252"):
            for sep in (";",",","\t"):
                try:
                    cand=pd.read_csv(io.BytesIO(b), sep=sep, encoding=enc, low_memory=False)
                    if cand.shape[1] > 3:
                        df=cand
                        break
                except Exception:
                    pass
            if df is not None:
                break
        if df is not None:
            print(name, df.shape, list(df.columns), flush=True)
            tables.append((name,df))
    if not tables:
        raise RuntimeError("No readable CSV/TXT found in ZIP")
    return tables

def pick_col(df, exact=(), contains=()):
    nmap={norm(c):c for c in df.columns}
    for e in exact:
        if norm(e) in nmap: return nmap[norm(e)]
    for c in df.columns:
        nc=norm(c)
        if all(norm(x) in nc for x in contains): return c
    return None

def to_num(s):
    return pd.to_numeric(s.astype(str).str.replace(".","",regex=False).str.replace(",",".",regex=False), errors="coerce").fillna(0)

def load_ans(yyyymm):
    url=f"https://dadosabertos.ans.gov.br/FTP/PDA/informacoes_consolidadas_de_beneficiarios/{yyyymm}/pda-024-icb-PE-{yyyymm[:4]}_{yyyymm[4:]}.zip"
    tabs=read_zip_tables(url)
    # choose the largest table with beneficiary quantity
    scored=[]
    for name,df in tabs:
        qty=pick_col(df, exact=("QT_BENEFICIARIO_ATIVO","QT_BENEFICIARIOS_ATIVOS"), contains=("BENEFICIARIO","ATIVO"))
        scored.append((1 if qty else 0, len(df), name, df))
    _,_,name,df=max(scored, key=lambda x:(x[0],x[1]))
    qty=pick_col(df, exact=("QT_BENEFICIARIO_ATIVO","QT_BENEFICIARIOS_ATIVOS"), contains=("BENEFICIARIO","ATIVO"))
    city=pick_col(df, exact=("NM_MUNICIPIO","MUNICIPIO"), contains=("MUNICIPIO",))
    citycode=pick_col(df, exact=("CD_MUNICIPIO","CO_MUNICIPIO"), contains=("MUNICIPIO","COD"))
    opid=pick_col(df, exact=("CD_OPERADORA","REGISTRO_OPERADORA"), contains=("OPERADORA","CD"))
    opname=pick_col(df, exact=("NM_RAZAO_SOCIAL","RAZAO_SOCIAL"), contains=("RAZAO","SOCIAL"))
    if not opname: opname=pick_col(df, exact=("NM_OPERADORA","NOME_OPERADORA"), contains=("OPERADORA","NOME"))
    modality=pick_col(df, exact=("MODALIDADE_OPERADORA","DE_MODALIDADE"), contains=("MODALIDADE",))
    cov=pick_col(df, exact=("DE_COBERTURA_ASSIST_PLAN","DE_COBERTURA_ASSISTENCIAL_PLANO"), contains=("COBERTURA","ASSIST"))
    segment=pick_col(df, exact=("DE_SEGMENTACAO_ASSISTENCIAL",), contains=("SEGMENTACAO","ASSIST"))
    if not qty or not (city or citycode):
        raise RuntimeError(f"ANS schema not recognized. columns={list(df.columns)}")
    work=df.copy()
    if city:
        work["_citynorm"]=work[city].map(norm)
        work["_city"]=work["_citynorm"].map(TARGET_BY_NORM)
    else:
        work["_code"]=work[citycode].astype(str).str.replace(r"\D","",regex=True).str[:6]
        work["_city"]=work["_code"].map(TARGET_BY_CODE)
    work=work[work["_city"].notna()].copy()
    filter_field=None; filter_values=[]
    # Prefer ANS's explicit plan coverage field. Médico-hospitalar includes mixed medical+odontological plans.
    if cov:
        vals=work[cov].dropna().astype(str).unique().tolist()
        print("ANS coverage values", vals[:100], flush=True)
        mask=work[cov].map(norm).str.contains("MEDICO|HOSPITAL", regex=True, na=False)
        if mask.any():
            work=work[mask].copy(); filter_field=cov; filter_values=sorted(set(work[cov].dropna().astype(str)))
    elif segment:
        vals=work[segment].dropna().astype(str).unique().tolist()
        print("ANS segment values", vals[:100], flush=True)
        # Exclude only exclusively dental rows; retain mixed medical-hospital + dental.
        sn=work[segment].map(norm)
        mask=~sn.str.fullmatch(r"ODONTOLOGICO|EXCLUSIVAMENTE ODONTOLOGICO|ODONTOLOGIA", na=False)
        work=work[mask].copy(); filter_field=segment; filter_values=sorted(set(work[segment].dropna().astype(str)))
    work["_qty"]=to_num(work[qty])
    totals=work.groupby("_city", dropna=False)["_qty"].sum().to_dict()
    operators=[]
    if opid or opname:
        groupcols=["_city"] + ([opid] if opid else []) + ([opname] if opname else []) + ([modality] if modality else [])
        g=work.groupby(groupcols, dropna=False)["_qty"].sum().reset_index()
        for _,r in g.iterrows():
            operators.append({"municipio":r["_city"],"registro_ans":str(r[opid]) if opid else None,"operadora":str(r[opname]) if opname else str(r[opid]),"modalidade":str(r[modality]) if modality else None,"beneficiarios":int(round(float(r["_qty"])))})
    return {"url":url,"table":name,"columns":list(map(str,df.columns)),"qty_col":qty,"city_col":city or citycode,"coverage_filter_field":filter_field,"coverage_filter_values":filter_values,"totals":{k:int(round(v)) for k,v in totals.items()},"operators":operators}

def parse_comp(v):
    s=re.sub(r"\D","",str(v))
    if len(s)>=6: return s[:6]
    return s

def load_cnes():
    url="https://s3.sa-east-1.amazonaws.com/ckan.saude.gov.br/Leitos_SUS/Leitos_csv_2026.zip"
    tabs=read_zip_tables(url)
    # concatenate compatible leitos tables
    dfs=[df for _,df in tabs]
    df=max(dfs, key=len).copy()
    city=pick_col(df, exact=("MUNICIPIO","NO_MUNICIPIO","NM_MUNICIPIO"), contains=("MUNICIPIO",))
    code=pick_col(df, exact=("CODUFMUN","CO_MUNICIPIO","CD_MUNICIPIO"), contains=("MUNICIPIO","CO"))
    uf=pick_col(df, exact=("UF","SG_UF"), contains=("UF",))
    cnes=pick_col(df, exact=("CNES","CO_CNES","COD_CNES"), contains=("CNES",))
    qty=pick_col(df, exact=("QT_EXIST","QT_EXISTENTE","QT_LEITOS_EXISTENTES"), contains=("QT","EXIST"))
    comp=pick_col(df, exact=("COMP","COMPETENCIA","COMPETEN"), contains=("COMP",))
    if not cnes or not qty or not (city or code):
        raise RuntimeError(f"CNES schema not recognized. columns={list(df.columns)}")
    work=df.copy()
    if uf:
        work=work[work[uf].map(norm).isin(["PE","PERNAMBUCO","26"])].copy()
    if comp:
        work["_comp"]=work[comp].map(parse_comp)
        valid=work["_comp"].str.match(r"^2026\d{2}$",na=False)
        if valid.any():
            latest=work.loc[valid,"_comp"].max(); work=work[work["_comp"]==latest].copy()
        else: latest=None
    else: latest=None
    if city:
        work["_city"]=work[city].map(norm).map(TARGET_BY_NORM)
    else:
        work["_code"]=work[code].astype(str).str.replace(r"\D","",regex=True).str[:6]
        work["_city"]=work["_code"].map(TARGET_BY_CODE)
    work=work[work["_city"].notna()].copy()
    work["_qty"]=to_num(work[qty])
    # Leitos dataset is hospital/bed-level; count distinct CNES with positive installed beds.
    per_est=work.groupby(["_city",cnes],dropna=False)["_qty"].sum().reset_index()
    per_est=per_est[per_est["_qty"]>0]
    agg=per_est.groupby("_city").agg(hospitais=(cnes,"nunique"),leitos=("_qty","sum")).reset_index()
    out={}
    for _,r in agg.iterrows(): out[r["_city"]]={"hospitais":int(r["hospitais"]),"leitos":int(round(float(r["leitos"]))) }
    return {"url":url,"columns":list(map(str,df.columns)),"city_col":city or code,"cnes_col":cnes,"beds_col":qty,"competence_col":comp,"competence":latest,"totals":out}

def minmax(vals, x):
    lo=min(vals); hi=max(vals)
    return 50.0 if hi==lo else 100.0*(x-lo)/(hi-lo)

def main():
    ans_now=load_ans("202606")
    ans_prev=load_ans("202506")
    cnes=load_cnes()
    cities=[]
    for city,meta in TARGETS.items():
        pop=meta["population"]
        ben=int(ans_now["totals"].get(city,0)); prev=int(ans_prev["totals"].get(city,0))
        coverage=100*ben/pop if pop else None
        growth=100*(ben-prev)/prev if prev else None
        hosp=int(cnes["totals"].get(city,{}).get("hospitais",0)); beds=int(cnes["totals"].get(city,{}).get("leitos",0))
        cities.append({"municipio":city,"codigo_ibge":meta["ibge6"],"populacao":pop,"beneficiarios":ben,"beneficiarios_12m_atras":prev,"cobertura":coverage,"crescimento_12m":growth,"hospitais":hosp,"leitos":beds,"hospitais_100k_hab":100000*hosp/pop if pop else None,"leitos_100k_hab":100000*beds/pop if pop else None,"hospitais_10k_ben":10000*hosp/ben if ben else None,"leitos_10k_ben":10000*beds/ben if ben else None})
    # operator concentration
    ops=ans_now["operators"]
    for c in cities:
        arr=[o for o in ops if o["municipio"]==c["municipio"] and o["beneficiarios"]>0]
        arr.sort(key=lambda o:o["beneficiarios"],reverse=True)
        total=sum(o["beneficiarios"] for o in arr)
        shares=[]
        for o in arr:
            o["participacao"]=100*o["beneficiarios"]/total if total else 0
            shares.append(o["participacao"])
        c["top3"]=sum(shares[:3]); c["top5"]=sum(shares[:5]); c["hhi"]=sum(s*s for s in shares)
    # scores
    comps={k:[c[k] if c[k] is not None else 0 for c in cities] for k in ["populacao","beneficiarios","cobertura","crescimento_12m","hospitais_10k_ben","leitos_10k_ben","hospitais_100k_hab"]}
    for c in cities:
        c["potencial"]=0.20*minmax(comps["populacao"],c["populacao"])+0.35*minmax(comps["beneficiarios"],c["beneficiarios"])+0.25*minmax(comps["cobertura"],c["cobertura"] or 0)+0.20*minmax(comps["crescimento_12m"],c["crescimento_12m"] or 0)
        c["pressao"]= (minmax(comps["hospitais_10k_ben"],c["hospitais_10k_ben"] or 0)+minmax(comps["leitos_10k_ben"],c["leitos_10k_ben"] or 0)+minmax(comps["hospitais_100k_hab"],c["hospitais_100k_hab"] or 0))/3
        for k,v in list(c.items()):
            if isinstance(v,float) and math.isfinite(v): c[k]=round(v,2)
    ops=[o for o in ops if o["municipio"] in TARGETS and o["beneficiarios"]>0]
    ops.sort(key=lambda o:(o["municipio"],-o["beneficiarios"]))
    out={
      "generated_at":datetime.now(timezone.utc).isoformat(),
      "scope":"Sprint 1 — Inteligência de Mercado em Saúde Privada — Recife",
      "cities":sorted(cities,key=lambda c:c["beneficiarios"],reverse=True),
      "operators":ops,
      "sources":{
        "ibge":{"name":"IBGE — Estimativas da População 2026","reference_date":"2026-07-01","url":"https://ftp.ibge.gov.br/Estimativas_de_Populacao/Estimativas_2026/estimativa_dou_2026.pdf"},
        "ans_current":{"name":"ANS — Informações Consolidadas de Beneficiários","competence":"2026-06","url":ans_now["url"],"coverage_filter_field":ans_now["coverage_filter_field"],"coverage_filter_values":ans_now["coverage_filter_values"]},
        "ans_previous":{"name":"ANS — Informações Consolidadas de Beneficiários","competence":"2025-06","url":ans_prev["url"]},
        "cnes":{"name":"Ministério da Saúde / CNES — Hospitais e Leitos 2026","competence":cnes["competence"],"url":cnes["url"],"convention":"Hospitais = CNES distintos presentes na base de leitos, com soma de leitos existentes > 0; leitos = soma de QT_EXIST na competência mais recente."}
      },
      "methodology":{"potential_weights":{"beneficiarios":0.35,"cobertura":0.25,"crescimento_12m":0.20,"populacao":0.20},"pressure_weights":{"hospitais_10k_beneficiarios":1/3,"leitos_10k_beneficiarios":1/3,"hospitais_100k_habitantes":1/3},"normalization":"min-max entre os 8 municípios","hhi_scale":"0–10.000"},
      "audit":{"ans_columns":ans_now["columns"],"cnes_columns":cnes["columns"]}
    }
    os.makedirs("data",exist_ok=True)
    with open("data/official.json","w",encoding="utf-8") as f: json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps({"cities":out["cities"],"sources":out["sources"]},ensure_ascii=False,indent=2),flush=True)

if __name__=="__main__": main()
