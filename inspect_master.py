import openpyxl

path = "/storage/emulated/0/AdminSeller/master_data.xlsx"
wb = openpyxl.load_workbook(path, data_only=True)
print("master_data sheets:", wb.sheetnames)
sheet = wb.active
for r in list(sheet.iter_rows(values_only=True))[:10]:
    if any(r):
        print(r)
