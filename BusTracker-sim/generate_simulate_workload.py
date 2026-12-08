# -*- coding: utf-8 -*-
import os
import re
import json
import ast
import random
import datetime
from math import erf, sqrt
from collections import Counter
from typing import Optional, List, Tuple, Dict

import numpy as np
import pandas as pd

############################################################
# 通用小工具
############################################################
def _safe_parse_json(s: str):
    """稳健解析 JSON/字面量字典，失败返回 {}。"""
    if not isinstance(s, str) or not s.strip():
        return {}
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        try:
            obj = ast.literal_eval(s)
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

def _log(msg: str, verbose: bool = True):
    if verbose:
        print(msg)

class _Timer:
    def __init__(self, name, verbose=True):
        self.name = name
        self.verbose = verbose
    def __enter__(self):
        import time
        self.t0 = time.time()
        return self
    def __exit__(self, exc_type, exc, tb):
        import time
        _log(f"[Time] {self.name}: {time.time() - self.t0:.2f}s", self.verbose)

def clean_sql(sql: str) -> str:
    sql = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
    sql = re.sub(r'--.*$', '', sql, flags=re.MULTILINE)
    sql = re.sub(r'\n+', '\n', sql).strip()
    return sql

############################################################
# ID-like 工具与常量
############################################################
ID_NAME_RE = re.compile(r"(?:^|_)id(?:$|_)", re.I)

# 文本型 ID 白名单 —— 这些列渲染时一律加引号（避免 varchar=int 报错）
TEXT_ID_BY_TABLE = {
    "m.agency": {"agency_id", "agency_id_id"},
    "m.trip": {"trip_id", "route_id", "agency_id"},
    "m.route": {"route_id"},
    "dv.notes_message": {"agency_id_id", "notice_id", "route_id"},
}

def looks_int(x: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", str(x)))

def extract_first_digits(s: str) -> Optional[str]:
    m = re.search(r"\d+", str(s))
    return m.group(0) if m else None

def stable_int_from_str(s: str, lo: int = 1, hi: int = 10 ** 9) -> int:
    # 简单 FNV-1a 变体
    h = 1469598103934665603
    for ch in str(s):
        h ^= ord(ch)
        h *= 1099511628211
        h &= (1 << 64) - 1
    return lo + (h % (hi - lo + 1))

def coerce_id_like_params(params: dict,
                          table_hint: str,
                          insert_data: Dict[str, Dict[str, List[str]]]) -> dict:
    """
    针对 id-like 字段（id、*_id、*_id_id 等）进行值修正：
      - 若命中 TEXT_ID_BY_TABLE 白名单列：强制“字符串”，仅去掉包裹引号；
      - 其它列尽量转为整数（池子优先 → 抓首个数字 → 稳定哈希）。
    """
    fixed = dict(params or {})
    table_hint_l = (table_hint or "").lower()
    text_id_cols = TEXT_ID_BY_TABLE.get(table_hint_l, set())

    def pick_from_pool(col: str) -> Optional[str]:
        # 先看表内
        if table_hint_l in insert_data and col in insert_data[table_hint_l]:
            cand = [v for v in insert_data[table_hint_l][col] if looks_int(str(v))]
            if cand:
                return str(cand[0])
        # 再全局兜底
        for t, cols in insert_data.items():
            if col in cols:
                cand = [v for v in cols[col] if looks_int(str(v))]
                if cand:
                    return str(cand[0])
        return None

    for k, v in list(fixed.items()):
        if not ID_NAME_RE.search(k):
            continue
        col = k[6:] if k.startswith("dummy_") else k
        col = re.sub(r"_id_id$", "_id", col, flags=re.I)

        # 文本型 id —— 不做整型化
        if col in text_id_cols:
            fixed[k] = str(v).strip("'\"")
            continue

        # 其它 id-like —— 尽量转 int
        if looks_int(v):
            fixed[k] = int(v); continue
        pv = pick_from_pool(col)
        if pv is not None:
            fixed[k] = int(pv); continue
        d = extract_first_digits(v)
        if d is not None:
            fixed[k] = int(d); continue
        fixed[k] = stable_int_from_str(f"{k}:{v}")
    return fixed

############################################################
# dv.notes_message 四联
############################################################
QUAD_TABLE = "dv.notes_message"
QUAD_COLS = ("user_id", "agency_id_id", "notice_id", "route_id")
QUAD_TEXT_COLS = {"agency_id_id", "notice_id", "route_id"}
QUAD_TPL_IDS = set()  # 运行时自动收集
_QUAD_CAND_CACHE = None
_QUAD_PER_TID = {}

def _quad_pick_rr(tid: str):
    """为每个模板维护一个独立的随机顺序池：首次打乱、逐个取，用完再洗牌。"""
    global _QUAD_CAND_CACHE, _QUAD_PER_TID
    cands = _QUAD_CAND_CACHE or ["0"]
    if tid not in _QUAD_PER_TID:
        pool = list(cands)
        random.shuffle(pool)
        _QUAD_PER_TID[tid] = {"pool": pool, "i": 0}
    st = _QUAD_PER_TID[tid]
    v = st["pool"][st["i"]]
    st["i"] += 1
    if st["i"] >= len(st["pool"]):
        random.shuffle(st["pool"])
        st["i"] = 0
    return v

def _build_route2trip_map(insert_data):
    mapping = {}
    for t in ("m.trip", "g.trip"):
        if t in insert_data and "route_id" in insert_data[t] and "trip_id" in insert_data[t]:
            rlist = insert_data[t]["route_id"]
            tlist = insert_data[t]["trip_id"]
            for r, tr in zip(rlist, tlist):
                try:
                    r_i = int(str(r)); tr_i = int(str(tr))
                except:
                    continue
                mapping.setdefault(r_i, []).append(tr_i)
    for k in list(mapping.keys()):
        mapping[k] = list(dict.fromkeys(mapping[k]))[:50]
    return mapping

def _quad_cols_present(sql_tpl: str) -> bool:
    cols = set(re.findall(r"\b(user_id|agency_id_id|notice_id|route_id)\b", sql_tpl, flags=re.I))
    return all(c in cols for c in QUAD_COLS)

def _quad_placeholder_map(sql_tpl: str) -> dict:
    m = {}
    for col in QUAD_COLS:
        hit = re.search(rf"(?i)\b{col}\b\s*=\s*(\{{\w+\}}|c\d+|:\w+|\$\d+)", sql_tpl)
        if hit:
            tok = hit.group(1)
            key = tok.strip("{}") if tok.startswith("{") and tok.endswith("}") else tok
            m[col] = key
    return m

def _precompute_quad_candidates(insert_data, max_scan=200000):
    rows = insert_data.get(QUAD_TABLE, {})
    if not rows:
        return ["0"]
    try:
        N = min(len(rows.get(c, [])) for c in QUAD_COLS)
    except ValueError:
        N = 0
    N = min(N, max_scan)
    eq_pool = []
    if N > 0:
        ucol = rows.get("user_id", [])
        acol = rows.get("agency_id_id", [])
        ncol = rows.get("notice_id", [])
        rcol = rows.get("route_id", [])
        for i in range(N):
            a = str(ucol[i]) if i < len(ucol) else ""
            b = str(acol[i]) if i < len(acol) else ""
            c = str(ncol[i]) if i < len(ncol) else ""
            d = str(rcol[i]) if i < len(rcol) else ""
            if a == b == c == d:
                eq_pool.append(a)
        if eq_pool:
            return list(dict.fromkeys(eq_pool))
    inter = None
    for col in QUAD_COLS:
        S = set(map(str, rows.get(col, [])[:max_scan]))
        inter = S if inter is None else inter & S
    if inter:
        return sorted(inter)
    union = []
    for col in QUAD_COLS:
        union += list(map(str, rows.get(col, [])[:max_scan]))
    if union:
        ints = []
        for v in union:
            try: ints.append(int(str(v)))
            except: pass
        if ints:
            return [str(max(ints))]
        from collections import Counter
        return [Counter(union).most_common(1)[0][0]]
    return ["0"]

############################################################
# Schema 解析 & dummy INSERT 生成
############################################################
def parse_schema(schema_sql: str) -> Dict[str, List[Tuple[str, str]]]:
    pattern = re.compile(
        r"CREATE TABLE\s+(?:IF NOT EXISTS\s+)?(?:`?(\w+)`?\.)?`?(\w+)`?\s*\((.*?)\)\s*;",
        re.DOTALL | re.IGNORECASE
    )
    tables: Dict[str, List[Tuple[str, str]]] = {}
    for match in pattern.finditer(schema_sql):
        schema_name = match.group(1)
        table_name = match.group(2)
        full_table_name = f"{schema_name}.{table_name}" if schema_name else table_name
        columns_str = match.group(3)
        columns: List[Tuple[str, str]] = []
        # 逐行合并，过滤约束/索引
        lines = columns_str.splitlines()
        col_lines, current_line = [], ""
        for line in lines:
            line = re.sub(r'--.*', '', line).strip()
            if not line:
                continue
            current_line = (current_line + " " + line).strip() if current_line else line
            if current_line.endswith(","):
                col_lines.append(current_line.rstrip(",").strip())
                current_line = ""
        if current_line:
            col_lines.append(current_line.rstrip(",").strip())
        for line in col_lines:
            if any(line.upper().startswith(prefix) for prefix in
                   ["PRIMARY KEY", "KEY", "UNIQUE", "CONSTRAINT", "INDEX", "FOREIGN KEY"]):
                continue
            col_match = re.match(r"`?(\w+)`?\s+([^,]+)", line)
            if col_match:
                col_name = col_match.group(1)
                col_type = col_match.group(2).strip().lower()
                columns.append((col_name, col_type))
        tables[full_table_name.lower()] = columns
    return tables

def generate_dummy_string(base_str, max_len):
    return base_str if len(base_str) <= max_len else base_str[:max_len]

ENUM_VALUES_MAP = {
    "dv.notescategory": ["stop", "route", "agency", "tiramisu", "trip"],
    "dv.t_about": ["complaint", "wish", "kudos", "talk"],
    "m.source_type": ["schedule", "historical", "real-time-user", "avl"],
}

def generate_dummy_value(col, dtype, row_num):
    # id-like 列名一律数字（再按表的 TEXT_ID_BY_TABLE 在渲染时加/不加引号）
    if ID_NAME_RE.search(str(col)):
        return str(row_num)
    local_seed = hash((col, row_num, 1024)) % (2 ** 32 - 1)
    random.seed(local_seed)
    dtype_lower = dtype.lower().strip()
    for enum_type, possible_values in ENUM_VALUES_MAP.items():
        if enum_type in dtype_lower:
            return f"'{random.choice(possible_values)}'"
    if re.search(r'\b(bool|boolean)\b', dtype_lower):
        return random.choice(["true", "false"])
    if re.search(r'\b(int|integer|smallint|bigint|serial)\b', dtype_lower):
        return str(row_num)
    if re.search(r'(float|double precision|decimal|numeric|real)', dtype_lower):
        return str(round(random.uniform(1.0, 1000.0), 2))
    if "date" in dtype_lower and "time" not in dtype_lower:
        base_date = datetime.date(2020, 1, 1)
        val_date = base_date + datetime.timedelta(days=row_num % 365)
        return f"'{val_date}'"
    if "time" in dtype_lower and "stamp" not in dtype_lower:
        base_time = datetime.datetime(2020, 1, 1, 0, 0, 0)
        val_time = base_time + datetime.timedelta(seconds=row_num)
        return f"'{val_time.strftime('%H:%M:%S')}'"
    if "timestamp" in dtype_lower or "datetime" in dtype_lower:
        base_dt = datetime.datetime(2020, 1, 1, 0, 0, 0)
        val_dt = base_dt + datetime.timedelta(seconds=row_num * 360)
        return f"'{val_dt.strftime('%Y-%m-%d %H:%M:%S')}'"
    match_varchar = re.search(r'(var)?char\((\d+)\)', dtype_lower)
    if match_varchar:
        max_len = int(match_varchar.group(2))
        raw_str = f"dummy_{col}_{row_num}"
        final_str = generate_dummy_string(raw_str, max_len)
        return f"'{final_str}'"
    return f"'dummy_{col}_{row_num}'"

def generate_dummy_data_for_table(table_columns, row_num):
    return [generate_dummy_value(col, dtype, row_num) for col, dtype in table_columns]

def generate_insert_statements(tables, table_params, row_count=10000, batch_size=2000):
    insert_sql_statements = []
    for table, _ in table_params.items():
        schema_table = None
        if table in tables:
            schema_table = table
        else:
            for full_name in tables:
                if full_name.lower().endswith("." + table.lower()) or full_name.lower() == table.lower():
                    schema_table = full_name
                    break
        if not schema_table:
            print(f"警告：模板中的表 {table} 在 schema 中未找到，跳过生成数据。")
            continue
        columns = tables[schema_table]
        col_names = [col for col, _ in columns]
        header = f"INSERT INTO {schema_table} ({', '.join(col_names)}) VALUES\n"
        values_batches = []
        for i in range(1, row_count + 1):
            row_values = generate_dummy_data_for_table(columns, i)
            values_batches.append("(" + ", ".join(row_values) + ")")
            if i % batch_size == 0:
                insert_sql_statements.append(header + ",\n".join(values_batches) + ";\n")
                values_batches = []
        if values_batches:
            insert_sql_statements.append(header + ", ".join(values_batches) + ";\n")
    return "\n".join(insert_sql_statements)

def parse_template_sqls(csv_file: str, known_tables: Optional[set] = None, verbose: bool = True) -> Dict[str, list]:
    df = pd.read_csv(csv_file)
    table_names = set()
    known_tables = set(t.lower() for t in (known_tables or set()))
    suffix_map: Dict[str, set] = {}
    for full in known_tables:
        suffix = full.split('.')[-1]
        suffix_map.setdefault(suffix, set()).add(full)
    KNOWN_SCHEMAS = {"dv", "g", "h", "m", "r"}

    def strip_with(sql):
        s = str(sql)
        m = re.search(r'\bSELECT\b', s, flags=re.IGNORECASE)
        return s[m.start():] if m else s

    def clean_ident(tok: str) -> str:
        t = tok.strip()
        t = re.sub(r'^\b(ONLY|LATERAL)\b\s+', '', t, flags=re.IGNORECASE)
        t = t.replace('`', '').replace('"', '')
        t = re.split(r'\bAS\b', t, flags=re.IGNORECASE)[0].strip()
        t = t.split()[0]
        return t

    def accept_token(tok: str):
        t = tok.lower()
        if t in known_tables:
            return t
        if '.' in t:
            sch, tail = t.split('.', 1)
            if sch in KNOWN_SCHEMAS and tail in suffix_map and len(suffix_map[tail]) == 1:
                return list(suffix_map[tail])[0]
            return None
        if t in suffix_map and len(suffix_map[t]) == 1:
            return list(suffix_map[t])[0]
        return None

    for raw in df.get("template_sql", []).dropna():
        sql = strip_with(raw)
        s = re.sub(r'\s+', ' ', sql)
        m_from = re.search(r'\bFROM\b\s+(.*)', s, flags=re.IGNORECASE)
        if m_from:
            tail = m_from.group(1)
            stop = re.split(r'\bWHERE\b|\bGROUP\b|\bORDER\b|\bHAVING\b|\bLIMIT\b|\bUNION\b|\bINTERSECT\b|\)', tail, flags=re.IGNORECASE)[0]
            for ch in re.split(r',', stop):
                ch = ch.strip()
                if not ch or ch.startswith('('):
                    continue
                left = clean_ident(ch)
                acc = accept_token(left)
                if acc:
                    table_names.add(acc)
        for jtok in re.findall(r'\bJOIN\b\s+([^\s,;]+)', s, flags=re.IGNORECASE):
            jt = clean_ident(jtok)
            acc = accept_token(jt)
            if acc:
                table_names.add(acc)
        for mt in re.findall(r'(?<![A-Za-z0-9_])((?:`|"|)?\b(?:' + '|'.join(KNOWN_SCHEMAS) + r')\b(?:`|"|)?\.(?:`|"|)?[A-Za-z_][A-Za-z0-9_]*?(?:`|"|)?)',
                              s, flags=re.IGNORECASE):
            t = clean_ident(mt)
            acc = accept_token(t)
            if acc:
                table_names.add(acc)
    _log(f"[TemplateScan] Detected {len(table_names)} tables from {csv_file}", verbose)
    for t in list(sorted(table_names))[:30]:
        _log("  - " + t, verbose)
    return {tbl: [] for tbl in sorted(table_names)}

def _resolve_template_csv() -> str:
    """始终读取原始模板，避免读写同一个文件导致串改。"""
    return os.path.join("tiramisu", "template_param_string_dict_modified.csv")

def generate_insert_file(row_count=20000, batch_size=2000, verbose: bool = True):
    output_dir = "tiramisu-sim"
    os.makedirs(output_dir, exist_ok=True)
    schema_file = "combinedTiramisuSchema.sql"
    if not os.path.exists(schema_file):
        print(f"错误：文件 {schema_file} 不存在，请确认当前目录下有该文件。")
        return
    with open(schema_file, "r", encoding="utf-8") as f:
        schema_sql = f.read()
    tables = parse_schema(schema_sql)
    _log(f"从 Schema 文件解析出 {len(tables)} 个表:", verbose)
    for tname, cols in tables.items():
        _log(f"  {tname}: {len(cols)} 列", verbose)

    template_csv = _resolve_template_csv()
    if not os.path.exists(template_csv):
        print(f"错误：文件 {template_csv} 不存在，请检查路径。")
        return
    df_dbg = pd.read_csv(template_csv)
    _log(f"[TemplateCSV] rows={len(df_dbg)}, has template_sql={df_dbg['template_sql'].notna().sum()}", verbose)
    _log("[TemplateCSV] sample: " + str(df_dbg['template_sql'].dropna().head(2).tolist()), verbose)

    known_tables = set(map(str.lower, tables.keys()))
    table_params = parse_template_sqls(template_csv, known_tables=known_tables, verbose=verbose)

    with _Timer("生成 INSERT 语句", verbose):
        insert_sql = generate_insert_statements(tables, table_params, row_count=row_count, batch_size=batch_size)

    output_file = os.path.join(output_dir, "insert.sql")
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(insert_sql)
    _log(f"\n生成的 INSERT 语句已保存到 {output_file}", verbose)

############################################################
# 用 insert.sql 更新特征 & （改）string_dict 从 request_log 聚合
############################################################
def vectorize_params(param_mapping: Dict[str, object]):
    feature_vector = []
    param_types = {}
    string_dict = {}
    string_index = 1
    for key, value in param_mapping.items():
        if isinstance(value, str):
            value = value.strip()
            if value.startswith("'") and value.endswith("'"):
                value = value[1:-1]
            if re.match(r'^[+-]?\d+\.\d+$', value):
                feature_vector.append(float(value)); param_types[key] = "float"
            elif re.match(r'^[+-]?\d+$', value):
                feature_vector.append(int(value)); param_types[key] = "int"
            elif re.match(r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$', value):
                date_time = value.split(' ')
                date_part = list(map(int, date_time[0].split('-')))
                time_part = list(map(int, date_time[1].split(':')))
                feature_vector.extend(date_part + time_part); param_types[key] = "datetime"
            else:
                if value not in string_dict:
                    string_dict[value] = string_index; string_index += 1
                feature_vector.append(string_dict[value]); param_types[key] = "string"
        elif isinstance(value, (int, float)):
            feature_vector.append(value)
            param_types[key] = "int" if isinstance(value, int) else "float"
        else:
            feature_vector.append(0); param_types[key] = "unknown"
    return feature_vector, param_types, string_dict

def parse_insert_sql(insert_sql_text: str) -> Dict[str, List[Dict[str, str]]]:
    dummy_data: Dict[str, List[Dict[str, str]]] = {}
    insert_pattern = re.compile(
        r"INSERT INTO\s+`?([\w\.]+)`?\s*\((.*?)\)\s*VALUES\s*(.+?);",
        re.DOTALL | re.IGNORECASE
    )
    for match in insert_pattern.finditer(insert_sql_text):
        table_name = match.group(1).lower()
        cols_str = match.group(2)
        values_str = match.group(3)
        columns = [col.strip(" `") for col in cols_str.split(",")]
        row_pattern = re.compile(r"\((.*?)\)(?:,|$)", re.DOTALL)
        for row_match in row_pattern.finditer(values_str):
            row_text = row_match.group(1)
            # 稳健分割（考虑引号内逗号）
            items, cur, in_quote, quote_ch = [], [], False, None
            for ch in row_text:
                if ch in ("'", '"'):
                    if not in_quote:
                        in_quote = True; quote_ch = ch
                    elif quote_ch == ch:
                        in_quote = False; quote_ch = None
                    cur.append(ch)
                elif ch == ',' and not in_quote:
                    items.append(''.join(cur).strip()); cur = []
                else:
                    cur.append(ch)
            if cur:
                items.append(''.join(cur).strip())
            if len(items) != len(columns):
                continue
            row_dict = dict(zip(columns, items))
            dummy_data.setdefault(table_name, []).append(row_dict)
    return dummy_data

def _build_string_dict_from_request_log(
    template_df: pd.DataFrame,
    req_csv_path: str,
    donor_tid_list: Optional[List[str]] = None
) -> Dict[str, Dict[str, int]]:
    """
    基于 request_log.csv 的 param_json + 模板里的 param_types + 模板 SQL（推断 cN->列名）
    为每个模板生成 string_dict（value->index）。
    - 优先使用 param_types 中标记为 'string' 的键；
    - 若 param_types 键是占位符（c1/c2），通过模板 SQL 映射到列名去取值；
    - 再加一层：把当前模板主表的 TEXT_ID_BY_TABLE 中文本型 id 列也并入 string 键；
    - 对 m.agency 且仍未拿到 agency_id_id 的，尝试从 donor（默认 ['aaa01739']）的日志值里借用补齐；
    - 仅当该模板聚到的映射非空时，才返回以用于覆盖。
    返回：{template_id: {value: idx, ...}, ...}
    """
    out: Dict[str, Dict[str, int]] = {}
    if not os.path.exists(req_csv_path):
        print(f"[Warn] request_log.csv 不存在：{req_csv_path}，跳过 string_dict 聚合。")
        return out

    # 读取并按时间排序
    req = pd.read_csv(req_csv_path, dtype=str).fillna("")
    if "ts" in req.columns:
        req = req.sort_values("ts")

    if "template_id" not in template_df.columns or "template_sql" not in template_df.columns:
        print("[Warn] template_df 缺少 template_id/template_sql 列，无法构建占位符映射。")
        return out

    # 先把 donor（如 aaa01739）的 agency_id_id 值收集出来（从日志里读）
    donor_tid_set = set(map(str, donor_tid_list or []))
    donor_agency_values: List[str] = []
    if not req.empty and donor_tid_set:
        for d_tid, g in req.groupby(req["template_id"].astype(str)):
            if d_tid not in donor_tid_set:
                continue
            for _, row in g.iterrows():
                pj = _safe_parse_json(row.get("param_json", "")) or {}
                if "agency_id_id" in pj and str(pj["agency_id_id"]).strip():
                    donor_agency_values.append(str(pj["agency_id_id"]).strip("'\""))
        donor_agency_values = list(dict.fromkeys(donor_agency_values))  # 去重保序

    # 遍历每个模板构建 string_dict
    for _, r in template_df.iterrows():
        tid = str(r.get("template_id", ""))
        if not tid:
            continue

        sql_tpl = str(r.get("template_sql", "") or "")
        types_map = _safe_parse_json(r.get("param_types", "")) or {}
        # 统一小写类型
        types_map = {str(k): str(v).lower() for k, v in types_map.items()}

        # （1）确定“候选 string 键”：先取 param_types==string 的键
        raw_string_keys = [k for k, typ in types_map.items() if typ == "string"]

        # （2）模板 SQL 推断占位符→列名映射
        ph2col = _infer_c_placeholder_map(sql_tpl)  # 如 {'c1':'agency_id_id', 'c2':'valid_now'}

        # （3）识别主表，补充“文本型 id 白名单列”为 string 键
        primary_tables = _template_primary_tables(sql_tpl)
        main_table = (primary_tables[0] if primary_tables else "").lower()
        extra_string_cols = set()
        if main_table:
            extra_string_cols |= TEXT_ID_BY_TABLE.get(main_table, set())

        # 把 raw_string_keys 里的占位符映射成列名；列名保留为自身
        candidate_keys: List[str] = []
        for k in raw_string_keys:
            if re.fullmatch(r"c\d+", str(k), flags=re.I) and k in ph2col:
                candidate_keys.append(ph2col[k])
            else:
                candidate_keys.append(k)
        # 并入文本型 id 列
        for col in extra_string_cols:
            if col not in candidate_keys:
                candidate_keys.append(col)

        # 从日志聚合这些 key 的取值（按出现顺序编号）
        if "template_id" not in req.columns or "param_json" not in req.columns:
            continue
        g = req[req["template_id"].astype(str) == tid]
        if g.empty:
            continue

        seen: Dict[str, int] = {}
        nxt = 1
        saw_agency_val = False  # 标记该模板是否实际收到了 agency_id_id
        for _, row in g.iterrows():
            pj = _safe_parse_json(row.get("param_json", "")) or {}
            if not pj:
                continue
            for key in candidate_keys:
                # 优先按列名取
                if key in pj and str(pj[key]).strip():
                    v = str(pj[key]).strip("'\"")
                    if key == "agency_id_id":
                        saw_agency_val = True
                    if v not in seen:
                        seen[v] = nxt; nxt += 1
                    continue
                # 如果 candidate 是占位符（极少数场景 param_json 也可能用了占位符键）
                if re.fullmatch(r"c\d+", key, flags=re.I) and key in pj and str(pj[key]).strip():
                    v = str(pj[key]).strip("'\"")
                    if v not in seen:
                        seen[v] = nxt; nxt += 1

        # 若主表是 m.agency 且没拿到 agency_id_id，尝试用 donor 的值补齐
        if (main_table == "m.agency") and (("agency_id_id" in candidate_keys) and (not saw_agency_val)):
            if donor_agency_values:
                for v in donor_agency_values:
                    if v not in seen:
                        seen[v] = nxt; nxt += 1

        if seen:
            out[tid] = seen

    return out

def update_sql_features():
    """
    - 更新 sql_features_modified.csv（保持向量化流程）
    - ★ string_dict 的来源：基于 request_log.csv + param_types 聚合；仅当非空时才覆盖。
    - 读模板：tiramisu/template_param_string_dict_modified.csv
      写模板：tiramisu-sim/template_param_string_dict_modified.csv
    """
    output_dir = "tiramisu-sim"
    os.makedirs(output_dir, exist_ok=True)
    insert_file = os.path.join(output_dir, "insert.sql")
    req_csv = os.path.join(output_dir, "request_log.csv")

    if not os.path.exists(insert_file):
        print(f"错误：文件 {insert_file} 不存在，请先生成 insert.sql！")
        return

    with open(insert_file, "r", encoding="utf-8") as f:
        insert_sql_text = f.read()
    dummy_data_mapping = parse_insert_sql(insert_sql_text)
    print(f"从 {insert_file} 中解析出 dummy 数据，涉及 {len(dummy_data_mapping)} 个表。")

    insert_data: Dict[str, Dict[str, List[str]]] = {}
    for table, rows in dummy_data_mapping.items():
        insert_data.setdefault(table, {})
        for row in rows:
            for col, val in row.items():
                clean_val = str(val).strip("'\"")
                insert_data[table].setdefault(col, []).append(clean_val)

    # ====== 读模板（原始） & sql_features ======
    template_csv = os.path.join("tiramisu", "template_param_string_dict_modified.csv")
    if not os.path.exists(template_csv):
        print(f"错误：模板文件 {template_csv} 不存在！")
        return
    template_df = pd.read_csv(template_csv)

    sql_features_csv = os.path.join("tiramisu", "sql_features_modified.csv")
    if not os.path.exists(sql_features_csv):
        print(f"错误：SQL 特征文件 {sql_features_csv} 不存在！")
        return
    sql_features_df = pd.read_csv(sql_features_csv)

    if 'template_id' not in sql_features_df.columns or 'template_id' not in template_df.columns:
        print("错误：缺少 'template_id' 列，无法进行关联更新！")
        return

    merge_cols = ['template_id', 'template_sql']
    if "param_types" in template_df.columns:
        merge_cols.append("param_types")
    else:
        print("警告：模板 CSV 中没有 'param_types' 列，将无法基于 request_log 精确生成 string_dict。")
    if "column_range" in template_df.columns:
        merge_cols.append("column_range")
    if "string_dict" in template_df.columns:
        merge_cols.append("string_dict")

    merged_df = pd.merge(sql_features_df, template_df[merge_cols], on='template_id', how='left')
    feature_cols = [col for col in sql_features_df.columns if col != 'template_id']

    # ====== 按 insert_data 做一次向量化（保持原流程，不用于 string_dict）======
    for idx, row in merged_df.iterrows():
        template_id = row.get('template_id')
        template_sql = row.get('template_sql')
        if not isinstance(template_sql, str):
            continue

        m_table = re.search(r'FROM\s+`?([\w\.]+)`?', template_sql, flags=re.IGNORECASE)
        if not m_table:
            continue
        primary_table = m_table.group(1).lower()

        if primary_table not in dummy_data_mapping or not dummy_data_mapping[primary_table]:
            found = False
            for key in dummy_data_mapping:
                if key.endswith("." + primary_table) or key == primary_table:
                    primary_table = key
                    found = True
                    break
            if not found:
                continue

        primary_dummy = random.choice(dummy_data_mapping[primary_table])

        param_mapping = {}
        placeholders = re.findall(r"\{(\w+)\}", template_sql)
        if placeholders:
            for ph in placeholders:
                if ph in primary_dummy:
                    val = primary_dummy[ph]
                    if isinstance(val, str) and val.startswith("'") and val.endswith("'"):
                        val = val[1:-1]
                    param_mapping[ph] = val
                else:
                    param_mapping[ph] = ""
        else:
            param_mapping = primary_dummy.copy()

        # id-like 纠偏
        param_mapping = coerce_id_like_params(param_mapping, table_hint=primary_table, insert_data={})
        new_query_feature, _, _ = vectorize_params(param_mapping)

        original_features = [row[col] for col in feature_cols]
        col_range_val = row.get('column_range', None)
        if col_range_val:
            try:
                col_range = ast.literal_eval(col_range_val)
            except Exception:
                col_range = None
        else:
            col_range = None

        if col_range and isinstance(col_range, list) and len(col_range) > 0:
            max_index = max(col_range)
            if len(original_features) < max_index:
                original_features.extend([0] * (max_index - len(original_features)))
            for i, pos in enumerate(col_range):
                if i < len(new_query_feature):
                    original_features[pos - 1] = new_query_feature[i]
        else:
            original_features = new_query_feature

        for i, col in enumerate(feature_cols):
            merged_df.at[idx, col] = original_features[i] if i < len(original_features) else 0

    # 写回新的 sql_features
    updated_sql_features_df = merged_df[sql_features_df.columns].copy()
    out_sql_features_csv = os.path.join("tiramisu-sim", "sql_features_modified.csv")
    updated_sql_features_df.to_csv(out_sql_features_csv, index=False, encoding="utf-8")

    # ====== ★ 关键改动：基于 request_log + param_types 重建每个模板的 string_dict（非空才覆盖） ★ ======
    # 从 request_log + 模板信息聚合 string_dict；若 m.agency 缺 agency_id_id，则借用 aaa01739 的值
    string_dict_by_tid = _build_string_dict_from_request_log(
        template_df=template_df,
        req_csv_path=req_csv,
        donor_tid_list=["aaa01739"]  # 你指定的 dv.notes_message 模板ID
    )
    template_df_updated = template_df.copy()

    def _maybe_override(orig_json_str: str, tid: str) -> str:
        new_map = string_dict_by_tid.get(str(tid), {})
        if isinstance(new_map, dict) and len(new_map) > 0:
            return json.dumps(new_map, ensure_ascii=False)
        # 否则保留原值（不覆盖）
        return orig_json_str

    if "string_dict" not in template_df_updated.columns:
        template_df_updated["string_dict"] = ""

    template_df_updated["string_dict"] = template_df_updated.apply(
        lambda r: _maybe_override(r.get("string_dict", ""), r.get("template_id", "")),
        axis=1
    )

    out_template_csv = os.path.join("tiramisu-sim", "template_param_string_dict_modified.csv")
    template_df_updated.to_csv(out_template_csv, index=False, encoding="utf-8")

    print(f"\n更新后的 sql_features 文件已保存到 {out_sql_features_csv}")
    print(f"更新后的 template 文件已保存到 {out_template_csv}（string_dict 仅在非空时覆盖，其余保持原样）")

############################################################
# 工作负载模拟（含：交织调度 + 末段三模板增强 + 回声预习 + Dexter 小时 Top-3）
############################################################
def _wipe_all_cNs_to_one(s: str) -> str:
    # 大小写不敏感，整词匹配，c1/c2/c3…统统替换成 1（无引号）
    return re.sub(r'(?i)\bc\d+\b', "1", s or "")

def _infer_c_placeholder_map(sql_tpl: str) -> Dict[str, str]:
    s = clean_sql(sql_tpl)
    ph2col = {}
    for m in re.finditer(r'([`"]?[A-Za-z_]\w*(?:\.[`"]?[A-Za-z_]\w*)?)\s*=\s*(c\d+)\b', s, flags=re.I):
        col_full, ph = m.group(1), m.group(2).lower()
        col = col_full.replace('`','').replace('"','').split('.')[-1]
        ph2col[ph] = col
    for m in re.finditer(r'(c\d+)\s*=\s*([`"]?[A-Za-z_]\w*(?:\.[`"]?[A-Za-z_]\w*)?)', s, flags=re.I):
        ph, col_full = m.group(1).lower(), m.group(2)
        col = col_full.replace('`','').replace('"','').split('.')[-1]
        ph2col[ph] = col
    return ph2col

def _render_sql_respecting_types(sql_tpl: str, par: dict) -> str:
    """
    专用于 dv.notes_message：
    - 先按列类型替换 {name} 与已识别的 cN
    - 最后**统一把任何残留的 c\d+ 全部替换为 1**（数字）
    """
    s = clean_sql(sql_tpl)
    table_hint = QUAD_TABLE
    text_id_cols = TEXT_ID_BY_TABLE.get(table_hint.lower(), set())
    # {name}
    for k, v in par.items():
        need_quote = (k in text_id_cols) or (not looks_int(str(v)))
        s = s.replace("{%s}" % k, f"'{v}'" if need_quote else str(int(v)))
    # cN (按列类型)
    col2ph = _quad_placeholder_map(sql_tpl)
    ph2col = {ph: col for col, ph in col2ph.items()}
    for ph, col in ph2col.items():
        val = par.get(ph, par.get(col, None))
        if val is None:
            continue
        rep = (str(int(val)) if looks_int(str(val)) else f"'{val}'")
        if col in QUAD_TEXT_COLS:
            rep = f"'{val}'"
        s = re.sub(rf"(?i)\b{re.escape(ph)}\b", rep, s)
    # ★ 最后一刀：任何残留 c\d+ → 1（不带引号）
    leftovers = set(re.findall(r'\bc\d+\b', s, flags=re.I))
    for ph in leftovers:
        s = re.sub(rf"(?i)\b{re.escape(ph)}\b", "1", s)
    return s

def extract_query_params(sql_template: str) -> List[str]:
    """提取条件中出现的列（col = ?）的列名，供参数规格推断。"""
    params: List[str] = []
    s = sql_template
    m = re.search(r'\bWHERE\b(.*?)(\bGROUP\b|\bORDER\b|\bLIMIT\b|;|$)', s, flags=re.IGNORECASE | re.DOTALL)
    if m:
        where_clause = m.group(1)
        for p in re.split(r'\bAND\b|\bOR\b', where_clause, flags=re.IGNORECASE):
            mm = re.search(
                r'([`"]?[A-Za-z_][\w`"]*(?:\.[`"]?[A-Za-z_][\w`"]*){0,2})\s*=\s*([A-Za-z_]\w*|\?|\$\d+|:\w+|c\d+|\'[^\']*\'|\d+)',
                p, flags=re.IGNORECASE)
            if mm:
                left = mm.group(1).replace('`', '').replace('"', '')
                col = left.split('.')[-1]
                params.append(col)
    for jm in re.finditer(r'\bJOIN\b\s+.*?\bON\b\s*(.*?)(?:\bJOIN\b|\bWHERE\b|\bGROUP\b|\bORDER\b|\bLIMIT\b|;|$)',
                          s, flags=re.IGNORECASE | re.DOTALL):
        on_clause = jm.group(1)
        for p in re.split(r'\bAND\b|\bOR\b', on_clause, flags=re.IGNORECASE):
            mm1 = re.search(
                r'([`"]?[A-Za-z_][\w`"]*(?:\.[`"]?[A-Za-z_][\w`"]*){0,2})\s*=\s*([A-Za-z_]\w*|\?|\$\d+|:\w+|c\d+|\d+|\'[^\']*\')',
                p, flags=re.IGNORECASE)
            mm2 = re.search(
                r'([A-Za-z_]\w*|\?|\$\d+|:\w+|c\d+|\d+|\'[^\']*\')\s*=\s*([`"]?[A-Za-z_][\w`"]*(?:\.[`"]?[A-Za-z_][\w`"]*){0,2})',
                p, flags=re.IGNORECASE)
            if mm1:
                left = mm1.group(1).replace('`', '').replace('"', '')
                col = left.split('.')[-1]
                params.append(col)
            elif mm2:
                right = mm2.group(2).replace('`', '').replace('"', '')
                col = right.split('.')[-1]
                params.append(col)
    seen, out = set(), []
    for c in params:
        if c not in seen:
            seen.add(c); out.append(c)
    return out

def extract_where_columns(sql_template: str) -> set:
    """更广义地统计 WHERE/ON 中出现的列名（两侧都抓列）。"""
    cols = set()
    s = clean_sql(sql_template)
    # 抓 a.col = b.col / a.col = 常量 的左右两侧列
    for mm in re.finditer(
        r'([`"]?[A-Za-z_][\w`"]*(?:\.[`"]?[A-Za-z_][\w`"]*)?)\s*=\s*([`"]?[A-Za-z_][\w`"]*(?:\.[`"]?[A-Za-z_][\w`"]*)?)',
        s, flags=re.I):
        left, right = mm.group(1), mm.group(2)
        def _to_col(token: str):
            token = token.replace('`', '').replace('"', '')
            part = token.split('.')[-1]
            if re.fullmatch(r'\d+|c\d+|:\w+|\$\d+|\?', part, flags=re.I):
                return None
            return part
        lcol = _to_col(left); rcol = _to_col(right)
        if lcol: cols.add(lcol)
        if rcol: cols.add(rcol)
    # 再抓 a.col IN (...) / BETWEEN 等
    for mm in re.finditer(r'([`"]?[A-Za-z_][\w`"]*(?:\.[`"]?[A-Za-z_][\w`"]*)?)\s+(IN|BETWEEN|LIKE)\b', s, flags=re.I):
        token = mm.group(1).replace('`', '').replace('"', '')
        cols.add(token.split('.')[-1])
    return cols

def _numeric_range_from_pool(pool):
    ints = []
    for v in pool:
        try:
            ints.append(int(str(v)))
        except:
            pass
    if not ints:
        return False, None, None
    return True, min(ints), max(ints)

def _collect_col_pool(insert_data, table_name, col):
    if table_name in insert_data and col in insert_data[table_name]:
        vals = insert_data[table_name][col]
        return list(dict.fromkeys([str(v) for v in vals]))
    pool = []
    for t, cols in insert_data.items():
        if col in cols:
            pool.extend([str(v) for v in cols[col]])
    return list(dict.fromkeys(pool)) if pool else []

def _template_primary_tables(sql: str, known_schemas=("dv", "g", "h", "m", "r")) -> List[str]:
    sql = re.sub(r'\s+', ' ', str(sql))
    tabs = set()
    m_from = re.search(r'\bFROM\b\s+(.*)', sql, flags=re.IGNORECASE)
    if m_from:
        tail = m_from.group(1)
        stop = re.split(r'\bWHERE\b|\bGROUP\b|\bORDER\b|\bHAVING\b|\)|\bLIMIT\b|\bUNION\b', tail, flags=re.IGNORECASE)[0]
        for ch in re.split(r',', stop):
            ch = ch.strip()
            if not ch or ch.startswith('('):
                continue
            t = ch.replace('`', '').replace('"', '')
            t = re.split(r'\bAS\b', t, flags=re.IGNORECASE)[0].strip().split()[0]
            if '.' in t and t.split('.')[0] in known_schemas:
                tabs.add(t.lower())
    for jtok in re.findall(r'\bJOIN\b\s+([^\s,;]+)', sql, flags=re.IGNORECASE):
        t = jtok.replace('`', '').replace('"', '')
        t = re.split(r'\bAS\b', t, flags=re.IGNORECASE)[0].strip().split()[0]
        if '.' in t and t.split('.')[0] in known_schemas:
            tabs.add(t.lower())
    return sorted(tabs)

def _season_day(t_min: np.ndarray):
    day = 24 * 60.0
    x = 2 * np.pi * (t_min % day) / day
    return 0.6 * np.sin(x) + 0.3 * np.sin(2 * x + 0.7)

def _season_week(t_min: np.ndarray):
    week = 7 * 24 * 60.0
    x = 2 * np.pi * (t_min % week) / week
    return 0.5 * np.sin(x - 1.0)

def _short_cycle(t_min: np.ndarray, period_min=10, phi=0.0):
    x = 2 * np.pi * (t_min % period_min) / period_min
    return 0.5 * np.sin(x + phi) + 0.2 * np.sign(np.sin(2 * x + phi))

def _event_series(T: int, events: Optional[List[Tuple[int, int, float]]]):
    E = np.zeros(T, dtype=float)
    for s, d, a in (events or []):
        s = int(s); d = int(d)
        if s >= T: continue
        e = min(T, s + d)
        win = np.arange(s, e)
        rel = np.arange(len(win))
        shape = np.exp(-0.5 * ((rel - len(win) / 3) / max(1.0, 0.3 * len(win))) ** 2)
        E[win] += a * (shape / (shape.max() if shape.max() > 0 else 1.0))
    return E

def _lambda_series(T, base_mu, a_day, a_week, a_short, short_p, phi, trend_slope, events):
    t = np.arange(T, dtype=float)
    lam = (base_mu
           * (1 + a_day * _season_day(t))
           * (1 + a_week * _season_week(t))
           * (1 + a_short * _short_cycle(t, short_p, phi))
           * (1 + _event_series(T, events))
           * (1 + trend_slope * (t / T - 0.5)))
    return np.clip(lam, 1e-6, None)

def _shared_latent(T, rho=0.97, sigma=0.08, seed=0):
    rng = np.random.RandomState(seed)
    z = np.zeros(T, dtype=float)
    for i in range(1, T):
        z[i] = rho * z[i - 1] + sigma * rng.randn()
    return z

def _smooth_step_vec(t_idx: np.ndarray, t0: float, tau: float):
    return 1.0 / (1.0 + np.exp(-(t_idx - t0) / max(1.0, tau)))

def _apply_switch_gain(
        lam: np.ndarray,
        tid: str,
        groups: Dict[str, List[str]],
        switch_min: int = 8 * 60,
        gain_hi: float = 1.35,
        gain_lo: float = 0.75,
        tau_minutes: int = 240,
        frac_switched: float = 0.80,
        rng: Optional[np.random.RandomState] = None,
):
    rng = rng or np.random.RandomState(seed=1024)
    if rng.rand() > frac_switched:
        return lam
    t = np.arange(len(lam), dtype=float)
    s = _smooth_step_vec(t, switch_min, tau_minutes)
    g = 0
    if tid in groups.get("G1", []): g = 1
    elif tid in groups.get("G2", []): g = 2
    if g == 1:
        pre, post = gain_hi, gain_lo
    elif g == 2:
        pre, post = gain_lo, gain_hi
    else:
        return lam
    logm = (1.0 - s) * np.log(pre) + s * np.log(post)
    m = np.exp(logm)
    return lam * m

def _phi(z): return 0.5 * (1.0 + erf(z / sqrt(2.0)))

def _mvnorm(k, Sigma, rng):
    L = np.linalg.cholesky(Sigma + 1e-6 * np.eye(k))
    return L @ rng.randn(k)

TARGET_TABLE_RULES: Dict[str, Dict[str, float]] = {
    "m.calendar": dict(after_boost=2.0, cold_start_bias=1.0, long_window_after=True, target=True),
    "dv.notes_message": dict(after_boost=1.8, cold_start_bias=1.0, long_window_after=True, target=True),
    "m.agency": dict(after_boost=1.6, cold_start_bias=0.8, long_window_after=True, target=True),
}
LEAD_LAG_BY_COL = {"route_id": -30, "trip_id": 45}
EVENT_TARGET_TABLES = {"m.calendar", "dv.notes_message"}
EVENT_TARGET_COLS = {"route_id", "trip_id"}

PARAM_FREQ_BOOST = {"route_id": 1.4, "trip_id": 1.2, "stop_id": 1.1, "agency_id": 1.15}

def _make_param_specs(template_row, t_to_ctx, insert_data: Dict[str, Dict[str, List[str]]]):
    sql_template = template_row["template_sql"]
    primary_tables = _template_primary_tables(sql_template)
    table_name = primary_tables[0] if primary_tables else ""
    query_params = extract_query_params(sql_template)

    # 关联表做补充值池
    join_tables = primary_tables[1:]
    related_cols = {}
    for join_table in join_tables:
        if join_table in insert_data:
            for col in insert_data[join_table]:
                if "id" in col.lower() or "code" in col.lower():
                    related_cols[col] = join_table

    specs = []
    for param in query_params:
        if param in related_cols:
            jt = related_cols[param]
            if param in insert_data.get(jt, {}):
                raw_vals = list(dict.fromkeys(insert_data[jt][param]))
                specs.append({"name": param,
                              "type": "int_choice" if raw_vals and all(looks_int(v) for v in raw_vals) else "str_choice",
                              "values": [int(v) for v in raw_vals] if raw_vals and all(looks_int(v) for v in raw_vals) else raw_vals,
                              "z_ix": query_params.index(param) % 5})
                continue
        if not table_name or table_name not in insert_data or param not in insert_data[table_name]:
            specs.append({"name": param, "type": "int", "min": 1, "max": 1000, "z_ix": query_params.index(param) % 5})
        else:
            raw_vals = list(dict.fromkeys(insert_data[table_name][param]))
            specs.append({"name": param,
                          "type": "int_choice" if raw_vals and all(looks_int(v) for v in raw_vals) else "str_choice",
                          "values": [int(v) for v in raw_vals] if raw_vals and all(looks_int(v) for v in raw_vals) else raw_vals,
                          "z_ix": query_params.index(param) % 5})

    # QUAD 强制一致
    def post_fn(vals: dict) -> dict:
        try:
            tid = str(template_row.get("template_id", "")).strip().lower()
            eligible = (tid in QUAD_TPL_IDS) or ((QUAD_TABLE in primary_tables) and _quad_cols_present(sql_template))
            if not eligible:
                return vals
            global _QUAD_CAND_CACHE
            if _QUAD_CAND_CACHE is None:
                _QUAD_CAND_CACHE = _precompute_quad_candidates(insert_data, max_scan=200000)
                np.random.RandomState(20250108).shuffle(_QUAD_CAND_CACHE)
                print(f"[NotesQuad] candidates prepared: n={len(_QUAD_CAND_CACHE)}")
            pick = _quad_pick_rr(tid)
            for k in ("c1","c2","c3","c4","user_id","agency_id_id","notice_id","route_id"):
                vals[k] = str(pick)
            col2ph = _quad_placeholder_map(sql_template)
            for col, ph in col2ph.items():
                vals[ph if not ph.lower().startswith("c") else ph] = str(pick)
            return vals
        except Exception:
            return vals

    return specs, post_fn

def generate_simulated_workload_from_templates(
        templates_csv_path: str,
        out_dir: str = "tiramisu-sim",
        horizon_minutes: int = 48 * 60,
        seed: int = 2025,
        switch_min: int = 8 * 60,
        K_rep_per_template: int = 4,
        mu_scale: float = 1.0,
        window_minutes: int = 60,
        verbose: bool = True,
        fixed_groups: Optional[Dict[str, List[str]]] = None,
        events: Optional[List[Tuple[int, int, float]]] = None,
        group_ratio: float = 0.55,
        gain_hi: float = 1.35,
        gain_lo: float = 0.75,
        switch_tau_minutes: int = 240,
        frac_switched: float = 0.80,
        insert_sql_path: str = os.path.join("tiramisu-sim", "insert.sql"),

        # ========= 交织/预习/DEX 控制 =========
        interleave_last_hours: int = 48,    # 最后交织的小时数
        interleave_active_k: int = 6,       # 每分钟参与的活跃模板数
        cycle_minutes: int = 12,            # 模板轮换周期
        interleave_total_scale: float = 0.35,
        preview_hours: int = 36,            # 切换点前的预习窗口
        preview_gain: float = 0.35,         # 预习强度占交织期比例
        min_templates_per_minute: int = 4,  # 每分钟至少多少模板拿到配额
        dexter_topk_per_hour: int = 3,      # 每小时写给 Dexter 的模板条数
        max_reqs_per_minute: int = 40       # 防爆表：每分钟最多请求数
):
    import csv

    global _QUAD_CAND_CACHE, QUAD_TPL_IDS
    _QUAD_CAND_CACHE = None
    QUAD_TPL_IDS.clear()

    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(templates_csv_path):
        raise FileNotFoundError(templates_csv_path)

    # 读取 insert.sql —— 构建 insert_data
    insert_data: Dict[str, Dict[str, List[str]]] = {}
    if os.path.exists(insert_sql_path):
        with open(insert_sql_path, "r", encoding="utf-8") as f:
            insert_sql_text = f.read()
        dummy_data = parse_insert_sql(insert_sql_text)
        for table, rows in dummy_data.items():
            if table not in insert_data:
                insert_data[table] = {}
            for row in rows:
                for col, val in row.items():
                    clean_val = str(val).strip("'\"")
                    insert_data[table].setdefault(col, []).append(clean_val)
        _log(f"[InsertData] 加载 {len(insert_data)} 个表的真实数据用于参数生成", verbose)
    else:
        _log(f"[Warning] 未找到 {insert_sql_path}，将使用随机参数", verbose)

    ROUTE2TRIPS = _build_route2trip_map(insert_data)

    # 载入模板（始终读原始）
    tpl_df = pd.read_csv(templates_csv_path)
    tpl_df = tpl_df.dropna(subset=["template_id", "template_sql"]).copy()
    tpl_df["template_id"] = tpl_df["template_id"].astype(str)
    tpl_df["template_sql"] = tpl_df["template_sql"].astype(str)
    _log(f"[Sim] Templates: {len(tpl_df)} rows, horizon={horizon_minutes} min", verbose)

    # 主表识别（目标规则与 QUAD）
    tpl_df["primary_tables"] = tpl_df["template_sql"].apply(lambda s: _template_primary_tables(s))
    armed_mask = (
        tpl_df["template_sql"].str.contains(r"\bfrom\s+dv\.notes_message\b", case=False, regex=True)
        & tpl_df["template_sql"].apply(_quad_cols_present)
    )
    armed_ids = tpl_df.loc[armed_mask, "template_id"].astype(str).str.lower().tolist()
    if armed_ids:
        QUAD_TPL_IDS.update(armed_ids)
        _log(f"[NotesQuad] armed templates: {armed_ids}", True)

    rng = np.random.RandomState(seed)
    T = horizon_minutes
    inter_start = max(0, min(T, switch_min))
    inter_end = min(T, inter_start + interleave_last_hours * 60)
    prev_start = max(0, inter_start - preview_hours * 60)
    prev_end = inter_start

    # 全局时序项
    z = _shared_latent(T, rho=0.97, sigma=0.08, seed=seed)
    events = events or [(6 * 60, 45, 0.8), (30 * 60, 30, 0.6), (42 * 60, 20, 0.9)]
    E_global = _event_series(T, events)
    _log(f"[Sim] Events: {events}", verbose)

    # 分组（交织前阶段）
    if fixed_groups:
        groups = {"G1": [str(x) for x in fixed_groups.get("G1", [])],
                  "G2": [str(x) for x in fixed_groups.get("G2", [])]}
    else:
        all_tids_list = tpl_df["template_id"].tolist()
        rng.shuffle(all_tids_list)
        split = int(len(all_tids_list) * group_ratio)
        g1 = set(all_tids_list[:split]); g2 = set(all_tids_list[split:])
        groups = {"G1": list(g1), "G2": list(g2)}
        _log(f"[SwitchGroups] G1={len(g1)}, G2={len(g2)}", True)

    # ---------- 第一段：为每个模板建立 specs/post_fn 与 λ_k(t) ----------
    tids = []
    registry = {}         # tid -> dict(sql_tpl, tabs, specs, post_fn)
    lam_by_tid = {}       # tid -> np.array(T,)

    for _, tpl in tpl_df.iterrows():
        tid = tpl["template_id"]
        sql_tpl = tpl["template_sql"]
        tabs = tpl["primary_tables"]

        def t_ctx(t_idx: int):
            return {"t": t_idx,
                    "day": float(_season_day(np.array([t_idx]))[0]),
                    "week": float(_season_week(np.array([t_idx]))[0]),
                    "z": float(z[t_idx])}

        specs, post_fn = _make_param_specs(tpl, t_ctx, insert_data)
        param_names_in_tpl = {sp["name"] for sp in specs}

        cfg = dict(
            base_mu=rng.uniform(1.0, 6.0),
            a_day=rng.uniform(0.25, 0.6),
            a_week=rng.uniform(0.1, 0.45),
            a_short=rng.uniform(0.05, 0.25),
            short_p=int(rng.choice([5, 10, 15])),
            phi=float(rng.uniform(0, 2 * np.pi)),
            trend=rng.uniform(-0.03, 0.03),
            beta_z=rng.uniform(0.15, 0.45),
        )
        lam = _lambda_series(T, cfg["base_mu"], cfg["a_day"], cfg["a_week"],
                             cfg["a_short"], cfg["short_p"], cfg["phi"], cfg["trend"], events)
        lam = lam * (1 + cfg["beta_z"] * z) * max(1e-9, float(mu_scale))

        # 列驱动相位
        total_shift = sum(int(LEAD_LAG_BY_COL[c]) for c in param_names_in_tpl if c in LEAD_LAG_BY_COL)
        if total_shift:
            lam = np.roll(lam, total_shift)

        # 交织前阶段才用 group 切换增益
        lam[:inter_start] = _apply_switch_gain(lam[:inter_start], tid, groups, switch_min=switch_min,
                                               gain_hi=gain_hi, gain_lo=gain_lo,
                                               tau_minutes=switch_tau_minutes,
                                               frac_switched=frac_switched, rng=rng)

        # TIER/事件增强（全时段）
        t_idx_vec = np.arange(T, dtype=float)
        if "agency_id" in param_names_in_tpl: lam *= 1.25
        if "route_id" in param_names_in_tpl:
            lam *= (1.0 + 0.7 * np.abs(_season_day(t_idx_vec)))
            lam *= (1.0 + 0.45 * np.abs(_season_week(t_idx_vec)))
            lam *= 1.35
        for col_name, boost in PARAM_FREQ_BOOST.items():
            if col_name in param_names_in_tpl:
                lam = lam * float(boost)
        if (set(tabs) & EVENT_TARGET_TABLES) or (param_names_in_tpl & EVENT_TARGET_COLS):
            lam = lam * (1.0 + 0.6 * E_global)

        registry[tid] = dict(sql_tpl=sql_tpl, tabs=tabs, specs=specs, post_fn=post_fn)
        lam_by_tid[tid] = lam
        tids.append(tid)

    K = len(tids)
    tid_index = {tid: i for i, tid in enumerate(tids)}
    lam_mat = np.stack([lam_by_tid[tid] for tid in tids], axis=1)  # [T, K]
    eps = 1e-12

    # ---------- 第二段：构建交织期与预习期的模板概率 π_t ----------
    def _softmax(x):
        x = np.asarray(x, dtype=float)
        x = x - x.max()
        ex = np.exp(x)
        s = ex.sum()
        return ex / (s if s > 0 else 1.0)

    pi = np.zeros((T, K), dtype=float)
    # 交织窗口
    for t in range(inter_start, inter_end):
        base_w = lam_mat[t] + eps
        base_w = base_w / base_w.sum()
        slot = (t - inter_start) // max(1, cycle_minutes)
        rng_slot = np.random.RandomState(seed + 10000 + int(slot))
        # 按 base_w 加权不放回抽样 active_k 个模板
        try:
            active_idx = rng_slot.choice(np.arange(K), size=min(interleave_active_k, K), replace=False, p=base_w)
        except ValueError:
            active_idx = rng_slot.choice(np.arange(K), size=min(interleave_active_k, K), replace=False)
        boost = np.ones(K, dtype=float)
        boost[active_idx] = 3.0
        p = base_w * boost
        p = p / p.sum()
        # 至少 min_templates_per_minute 个模板获得非零概率
        top_idx = np.argsort(-p)[:min(min_templates_per_minute, K)]
        p = np.zeros_like(p)
        p[top_idx] = 1.0 / len(top_idx)
        pi[t] = p

    # 预习窗口（对齐交织节律但更弱）
    span = max(1, inter_end - inter_start)
    for t in range(prev_start, prev_end):
        ref = inter_start + ((t - prev_start) % span)
        p = pi[ref].copy()
        if p.sum() == 0:
            p = np.ones(K) / K
        pi[t] = p

    # ---------- 第三段：逐分钟生成请求（交织/预习/普通 三阶段） ----------
    req_rows = []
    # 每小时模板计数，用于 Dexter Top-3
    hour_bucket = {}  # hour_idx -> Counter({tid: count})

    def _gen_one_request(t_idx: int, tid: str):
        rinfo = registry[tid]
        specs = rinfo["specs"]; post_fn = rinfo["post_fn"]; tabs = rinfo["tabs"]
        k = len(specs)
        if k > 0:
            Sigma = np.full((k, k), 0.2); np.fill_diagonal(Sigma, 1.0)
            _ = _mvnorm(k, Sigma, rng)
        vals = {}
        for spec in specs:
            if spec["type"] in ("int_choice","str_choice"):
                vals[spec["name"]] = random.choice(spec.get("values", [1]))
            elif spec["type"] == "int":
                vals[spec["name"]] = int(random.uniform(1, 1000))
            else:
                vals[spec["name"]] = 1
        vals = post_fn(vals)
        if "route_id" in vals and any(s["name"] == "trip_id" for s in specs):
            r = vals["route_id"]
            if isinstance(r, str) and r.isdigit(): r = int(r)
            if isinstance(r, int) and r in ROUTE2TRIPS and ROUTE2TRIPS[r]:
                vals["trip_id"] = random.choice(ROUTE2TRIPS[r])
        table_hint = tabs[0] if tabs else ""
        vals = coerce_id_like_params(vals, table_hint=table_hint, insert_data=insert_data)
        ts = (datetime.datetime(2025, 1, 1, 0, 0, 0) + datetime.timedelta(minutes=int(t_idx))).isoformat()
        req_rows.append({"ts": ts, "template_id": str(tid), "param_json": json.dumps(vals, ensure_ascii=False), "freq": 1})
        h = t_idx // 60
        hour_bucket.setdefault(h, Counter())
        hour_bucket[h][str(tid)] += 1

    for t in range(T):
        if inter_start <= t < inter_end:
            Ltot = float(lam_mat[t].sum()) * interleave_total_scale
            Ltot = min(Ltot, max_reqs_per_minute)
            c_total = rng.poisson(max(Ltot, 0.0))
            if c_total > 0:
                p = pi[t]
                if p.sum() == 0:
                    p = np.ones(K) / K
                alloc = rng.multinomial(c_total, p)
                for idx, c in enumerate(alloc):
                    if c <= 0:
                        continue
                    tid = tids[idx]
                    for _ in range(int(c)):
                        _gen_one_request(t, tid)

        elif prev_start <= t < prev_end:
            Ltot = float(lam_mat[t].sum()) * interleave_total_scale * preview_gain
            Ltot = min(Ltot, max_reqs_per_minute)
            c_total = rng.poisson(max(Ltot, 0.0))
            if c_total > 0:
                p = pi[t]
                if p.sum() == 0:
                    p = np.ones(K) / K
                alloc = rng.multinomial(c_total, p)
                for idx, c in enumerate(alloc):
                    if c <= 0:
                        continue
                    tid = tids[idx]
                    for _ in range(int(c)):
                        _gen_one_request(t, tid)

        else:
            for idx, tid in enumerate(tids):
                lam = lam_mat[t, idx]
                c = rng.poisson(lam)
                if c <= 0:
                    continue
                c = int(min(c, max_reqs_per_minute))
                for _ in range(c):
                    _gen_one_request(t, tid)

    # ---------- 第四段：生成 Dexter 的小时窗口代表 SQL（Top-3/小时） ----------
    dex_rows = []
    for h, cnts in sorted(hour_bucket.items()):
        if not cnts:
            continue
        top = [tid for tid, _ in cnts.most_common(max(1, dexter_topk_per_hour))]
        if len(top) < dexter_topk_per_hour:
            for tid in tids:
                if tid not in top:
                    top.append(tid)
                if len(top) >= dexter_topk_per_hour:
                    break
        ws = (datetime.datetime(2025, 1, 1) + datetime.timedelta(hours=h)).isoformat()
        we = (datetime.datetime(2025, 1, 1) + datetime.timedelta(hours=h+1)).isoformat()
        for tid in top[:dexter_topk_per_hour]:
            rinfo = registry[tid]
            specs = rinfo["specs"]; post_fn = rinfo["post_fn"]; tabs = rinfo["tabs"]
            # 采一份代表参数
            vals = {}
            for spec in specs:
                if spec["type"] in ("int_choice","str_choice"):
                    vals[spec["name"]] = random.choice(spec.get("values", [1]))
                elif spec["type"] == "int":
                    vals[spec["name"]] = int(random.uniform(1, 1000))
                else:
                    vals[spec["name"]] = 1
            vals = post_fn(vals)
            table_hint = tabs[0] if tabs else ""
            vals = coerce_id_like_params(vals, table_hint=table_hint, insert_data=insert_data)

            sql_tpl = rinfo["sql_tpl"]
            if QUAD_TABLE in (tabs or []):
                sql_repr = _render_sql_respecting_types(sql_tpl, vals)
            else:
                sql_repr = clean_sql(sql_tpl)
                union_text_id_cols = set()
                for _t in (tabs or []):
                    union_text_id_cols |= TEXT_ID_BY_TABLE.get(_t.lower(), set())
                for kname, v in vals.items():
                    need_quote = (kname in union_text_id_cols) or (not looks_int(v))
                    repv = f"'{v}'" if need_quote else str(int(v))
                    sql_repr = sql_repr.replace("{%s}" % kname, repv)
                ph2col = _infer_c_placeholder_map(sql_tpl)
                for ph, col in ph2col.items():
                    if col in vals:
                        v = vals[col]
                        need_quote = (col in union_text_id_cols) or (not looks_int(v))
                        repv = f"'{v}'" if need_quote else str(int(v))
                        sql_repr = re.sub(rf"(?i)\b{re.escape(ph)}\b", repv, sql_repr)
                leftovers = set(re.findall(r'\bc\d+\b', sql_repr, flags=re.I))
                for ph in leftovers:
                    sql_repr = re.sub(rf"(?i)\b{re.escape(ph)}\b", "1", sql_repr)
            sql_repr = _wipe_all_cNs_to_one(sql_repr)

            dex_rows.append({
                "window_start": ws,
                "window_end": we,
                "template_id": tid,
                "sql_text": sql_repr,
                "frequency": float(cnts.get(tid, 0))
            })

    # 写盘前保险：notes_message 的 4 列类型纠正（user_id 无引号，其余三列加引号）并统一替换残留 cN
    pat_user_q = re.compile(r"(\buser_id\s*=\s*)'(\d+)'", re.I)
    pat_agency_noq = re.compile(r"(\bagency_id_id\s*=\s*)(\d+)(?!')", re.I)
    pat_notice_noq = re.compile(r"(\bnotice_id\s*=\s*)(\d+)(?!')", re.I)
    pat_route_noq = re.compile(r"(\broute_id\s*=\s*)(\d+)(?!')", re.I)
    for r in dex_rows:
        s = r.get("sql_text", "")
        s = _wipe_all_cNs_to_one(s)
        if re.search(r"\bfrom\s+dv\.notes_message\b", s, flags=re.I):
            s = pat_user_q.sub(r"\1\2", s)
            s = pat_agency_noq.sub(r"\1'\2'", s)
            s = pat_notice_noq.sub(r"\1'\2'", s)
            s = pat_route_noq.sub(r"\1'\2'", s)
        r["sql_text"] = s

    # ---------- 第五段：写出 CSV（清洗 template_id，防止异常） ----------
    import csv
    df_req = pd.DataFrame(req_rows, columns=['ts', 'template_id', 'param_json', 'freq'])

    valid_tids = set(tids)

    def _sanitize_tid_cell(x: object) -> Optional[str]:
        s = str(x).strip()
        if s in valid_tids:
            return s
        # 看起来像 {"19052": 2348} 或 {'19052': 2348} 的字符串，提取出 key
        m = re.search(r'["\']([A-Za-z0-9_\-:]+)["\']\s*:\s*\d+', s)
        if m and m.group(1) in valid_tids:
            return m.group(1)
        # 极端情况：纯数字但不在 valid 列表，放弃
        return None

    df_req['template_id'] = df_req['template_id'].apply(_sanitize_tid_cell)
    before = len(df_req)
    df_req = df_req.dropna(subset=['template_id'])
    dropped = before - len(df_req)
    if dropped > 0:
        print(f"[Sanity] dropped {dropped} malformed request rows (invalid template_id)")

    # 统一转 str，强制全列加引号，防工具误切
    df_req = df_req.astype(str)
    df_req.to_csv(os.path.join(out_dir, "request_log.csv"),
                  index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    df_dex = pd.DataFrame(dex_rows, columns=['window_start','window_end','template_id','sql_text','frequency'])
    df_dex.to_csv(os.path.join(out_dir, "workload_oracle.csv"),
                  index=False, encoding="utf-8", quoting=csv.QUOTE_ALL)

    _log("[OK] 多尺度+交织模拟完成：", verbose)
    _log(f" - {os.path.join(out_dir, 'request_log.csv')} (rows={len(df_req)})", verbose)
    _log(f" - {os.path.join(out_dir, 'workload_oracle.csv')} (rows={len(df_dex)})", verbose)

    # 摘要
    sw_ts = (datetime.datetime(2025, 1, 1) + datetime.timedelta(minutes=switch_min)).isoformat()
    pre_cnt = Counter(); post_cnt = Counter()
    for _, r in df_req.iterrows():
        (pre_cnt if r["ts"] < sw_ts else post_cnt)[r["template_id"]] += 1
    rows = []
    for tid in sorted(set(list(pre_cnt.keys()) + list(post_cnt.keys()))):
        rows.append(dict(
            template_id=tid,
            pre=pre_cnt[tid],
            post=post_cnt[tid],
            ratio=round((post_cnt[tid] + 1) / (pre_cnt[tid] + 1), 3),
        ))
    sum_path = os.path.join(out_dir, "workload_summary_by_template.csv")
    pd.DataFrame(rows).to_csv(sum_path, index=False)
    _log(f"[Summary] by-template saved: {sum_path}", True)

############################################################
# Main
############################################################
if __name__ == "__main__":
    FIXED_SEED = 1024
    random.seed(FIXED_SEED)
    np.random.seed(FIXED_SEED)

    # 1) 从 schema/template 生成 insert.sql
    generate_insert_file(row_count=20000, batch_size=2000, verbose=True)

    # 2) 生成 7 天序列，切到第 5 天；产出 request_log.csv / workload_oracle.csv
    H = 7 * 24 * 60
    SW = 5 * 24 * 60
    generate_simulated_workload_from_templates(
        templates_csv_path=_resolve_template_csv(),
        out_dir="tiramisu-sim",
        horizon_minutes=H,
        switch_min=SW,
        seed=2025,
        K_rep_per_template=6,
        mu_scale=0.15,
        window_minutes=60,
        verbose=True,
        fixed_groups={"G1": ["tid_1", "tid_2", "tid_3"],
                      "G2": ["tid_4", "tid_5", "tid_6", "tid_7"]},
        events=[
            (4 * 24 * 60 + 12 * 60, 60, 0.25),
            (1 * 24 * 60 + 8 * 60, 45, 0.5),
            (2 * 24 * 60 + 8 * 60, 45, 0.5),
            (3 * 24 * 60 + 8 * 60, 45, 0.5),
            (4 * 24 * 60 + 8 * 60, 45, 0.5),
            (5 * 24 * 60 + 8 * 60, 45, 0.5),
            (6 * 24 * 60 + 8 * 60, 45, 0.5),
        ],
        group_ratio=0.55,
        gain_hi=1.35,
        gain_lo=0.75,
        switch_tau_minutes=240,
        frac_switched=0.80,

        # 交织/预习/DEX 参数
        interleave_last_hours=48,
        interleave_active_k=6,
        cycle_minutes=12,
        interleave_total_scale=0.35,
        preview_hours=36,
        preview_gain=0.35,
        min_templates_per_minute=4,
        dexter_topk_per_hour=3,
        max_reqs_per_minute=40,
    )

    # 3) 基于“真实生成的 request_log.csv + 模板 param_types”
    #    更新 features；string_dict 仅非空时覆盖，写到 tiramisu-sim/ 下
    update_sql_features()
