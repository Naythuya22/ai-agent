from pathlib import Path
import json
p = Path.home() / '.ai-agent' / 'code_projects.json'
if p.exists():
    print(p.read_text())
else:
    print('no file')
