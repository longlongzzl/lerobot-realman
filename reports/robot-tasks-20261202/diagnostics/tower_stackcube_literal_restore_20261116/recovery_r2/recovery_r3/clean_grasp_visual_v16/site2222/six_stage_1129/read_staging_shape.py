from pathlib import Path
import base64,ast,zlib
h=Path(__file__).resolve().parent
t=(h/'stage_pad_closure_ordered.py').read_text()
body=zlib.decompress(base64.b64decode(next(n.value for n in ast.walk(ast.parse(t)) if isinstance(n,ast.Constant) and isinstance(n.value,bytes)))).decode().split('def sha(b):',1)[1]
print('\n'.join(line[:270] for line in body.splitlines() if any(k in line for k in ['proof','CANDIDATE','SHA256','write','ROW','ready','print(', 'long','W='])))

