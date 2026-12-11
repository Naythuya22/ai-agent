import openpyxl, os

base = "/storage/emulated/0/AdminSeller/"
for f in os.listdir(base):
    if f.endswith('.xlsx'):
        path = os.path.join(base, f)
        try:
            wb = openpyxl.load_workbook(path, data_only=True)
            print(f"\nFile: {f} | Sheets: {wb.sheetnames}")
            for name in wb.sheetnames:
                sheet = wb[name]
                rows = [r for r in sheet.iter_rows(values_only=True) if any(r)]
                print(f"  - {name}: {len(rows)} non-empty rows. Header: {rows[0] if rows else 'Empty'}")
        except Exception as e:
            print(f"File: {f} | Error: {e}")
