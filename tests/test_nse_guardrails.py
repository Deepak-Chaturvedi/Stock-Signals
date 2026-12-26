import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import export_web_data as ewd  # noqa: E402
import nse_guardrails as ng  # noqa: E402


def test_parse_nse_sec_list_csv():
    sample = (
        "Symbol,Series,Security Name,Band\n"
        "RELIANCE,EQ,Reliance Industries,No Band\n"
        "SMALLCO,EQ,Small Co Ltd,5\n"
        "TINYCO,BE,Tiny Co Ltd,2\n"
        "NORMALCO,EQ,Normal Co Ltd,20\n"
        "BOND1,N1,Some NCD,5\n"
    )
    parsed = ng.parse_nse_sec_list_csv(sample)
    assert "RELIANCE" not in parsed
    assert parsed["SMALLCO"] == 5
    assert parsed["TINYCO"] == 2
    assert parsed["NORMALCO"] == 20
    assert "BOND1" not in parsed


def test_parse_nse_reg_ind_csv():
    sample = (
        "Symbol,GSM Stage,Long Term ASM,Short Term ASM,ESM Stage,IRP/IBC\n"
        "CLEANCO,-,-,-,-,-\n"
        "ESMSTK,-,-,-,Stage I,-\n"
        "ASMSTK,-,Stage II,-,-,-\n"
        "BOTHSTK,-,Stage I,-,Stage II,-\n"
    )
    parsed = ng.parse_nse_reg_ind_csv(sample)
    assert "CLEANCO" not in parsed
    assert parsed["ESMSTK"] == "ESM-1"
    assert parsed["ASMSTK"] == "ASM-LT2"
    # ESM takes precedence over ASM-LT
    assert parsed["BOTHSTK"] == "ESM-2"

    # Official NSE REG_IND sentinel: "100" means Not Applicable / Clean
    reg_ind_real = (
        "ScripCode,Symbol,Series,GSM,Long_Term_Additional_Surveillance_Measure (Long Term ASM),"
        "Insolvency_Resolution_Process(IRP),Short_Term_Additional_Surveillance_Measure (Short Term ASM),ESM\n"
        "NA,20MICRONS,EQ,100,100,100,100,100\n"
        "NA,21STCENMGM,BE,100,100,100,100,1\n"
        "NA,LTASM1,EQ,100,1,100,100,100\n"
    )
    parsed_real = ng.parse_nse_reg_ind_csv(reg_ind_real)
    assert "20MICRONS" not in parsed_real
    assert parsed_real["21STCENMGM"] == "ESM-1"
    assert parsed_real["LTASM1"] == "ASM-LT1"


def test_update_and_export_guardrails_flagged_only(tmp_path):
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE STOCK_DETAILS (SYMBOL TEXT, COMPANY_NAME TEXT, EXCHANGE TEXT, UPDATE_DATE TEXT)"
    )
    conn.executemany(
        "INSERT INTO STOCK_DETAILS VALUES (?, ?, ?, ?)",
        [
            ("RELIANCE", "Reliance", "NSE", "2026-12-25"),
            ("NORMAL20", "Normal 20", "NSE", "2026-12-25"),
            ("TIGHT5", "Tight 5", "NSE", "2026-12-25"),
            ("SURVCO", "Surv Co", "NSE", "2026-12-25"),
        ],
    )
    conn.commit()
    conn.close()

    res = ng.update_stock_guardrails(
        db_path,
        band_map={"NORMAL20": 20, "TIGHT5": 5, "SURVCO": 10},
        surv_map={"SURVCO": "ESM-1"},
    )
    assert res["band_updated"] == 3
    assert res["tight_bands"] == 1
    assert res["surv_updated"] == 1

    # Calling with empty maps must preserve existing values
    ng.update_stock_guardrails(db_path, band_map={}, surv_map={})

    conn = sqlite3.connect(str(db_path))
    gmap = ewd._load_guardrails_map(conn.cursor())
    conn.close()

    # Unflagged 20% stock is omitted to keep web_core.json tiny
    assert "RELIANCE" not in gmap
    assert "NORMAL20" not in gmap
    assert gmap["TIGHT5"] == [None, 5]
    assert gmap["SURVCO"] == ["ESM-1", 10]
