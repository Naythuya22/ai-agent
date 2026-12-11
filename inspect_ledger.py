import openpyxl

path = "/storage/emulated/0/AdminSeller/ledger_data.xlsx"
wb = openpyxl.load_workbook(path, data_only=True)
sheet = wb.active
rows = list(sheet.iter_rows(values_only=True))
print("Total rows:", len(rows))
non_empty = [r for r in rows if any(r)]
print("Non-empty rows:", len(non_empty))
for r in non_empty[:10]:
    print(r)
