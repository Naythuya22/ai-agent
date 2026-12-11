from pathlib import Path
import json

p = Path.home() / '.ai-agent' / 'code_projects.json'
data = json.loads(p.read_text())
data["projects"].append({
    "id": "f1a2b3c4",
    "name": "ai-agent-live",
    "path": "/data/data/com.termux/files/home/ai-agent",
    "created": "2026-12-09T00:00:00",
    "last_used": "2026-12-09T00:00:00",
    "backend": "builtin",
    "model": None
})
p.write_text(json.dumps(data, indent=2, ensure_ascii=False))
print("Added successfully")
