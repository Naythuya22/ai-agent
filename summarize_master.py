import openpyxl

path = "/storage/emulated/0/AdminSeller/master_data.xlsx"
wb = openpyxl.load_workbook(path, data_only=True)

for sheet_name in wb.sheetnames:
    sheet = wb[sheet_name]
    rows = list(sheet.iter_rows(values_only=True))
    non_empty = [r for r in rows if any(r)]
    print(f"\n--- Sheet: {sheet_name} (Total rows: {len(non_empty)}) ---")
    for r in non_empty[:5]:
        print(r)
