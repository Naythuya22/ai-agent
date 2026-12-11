import openpyxl

path = "/storage/emulated/0/AdminSeller/ledger_data.xlsx"
wb = openpyxl.load_workbook(path, data_only=True)
print("Sheets:", wb.sheetnames)
sheet = wb.active
for row in sheet.iter_rows(max_row=5, values_only=True):
    print(row)
