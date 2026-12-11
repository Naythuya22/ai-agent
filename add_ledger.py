import openpyxl
import os
from datetime import datetime

path = "/storage/emulated/0/AdminSeller/ledger_data.xlsx"

# ဖိုင်ရှိမရှိ စစ်မယ်၊ မရှိရင် အသစ်ဆောက်မယ်
if not os.path.exists(path):
    wb = openpyxl.Workbook()
    sheet = wb.active
    sheet.append(['Date', 'Name', 'Description', 'Amount', 'Status', 'SettledAt', 'SettledBy'])
    wb.save(path)

wb = openpyxl.load_workbook(path)
sheet = wb.active

# စာရင်းအသစ် ထည့်မည် (ကိုနိုင် စားစရိတ် ၅၀၀၀)
today = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
new_row = [today, "ကိုနိုင်", "စားစရိတ်", 5000, "Pending", "", ""]
sheet.append(new_row)

wb.save(path)
print("SUCCESS")
