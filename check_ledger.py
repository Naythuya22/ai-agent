import openpyxl

path = "/storage/emulated/0/AdminSeller/ledger_data.xlsx"
wb = openpyxl.load_workbook(path, data_only=True)
sheet = wb.active
for r in sheet.iter_rows(values_only=True):
    print(r)
