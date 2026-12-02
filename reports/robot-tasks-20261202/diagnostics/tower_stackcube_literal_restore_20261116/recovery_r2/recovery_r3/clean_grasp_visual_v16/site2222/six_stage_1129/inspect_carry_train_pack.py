from pathlib import Path
import base64,zlib,ast,json,sys
h=Path(__file__).resolve().parent
def unpack(n):
    tree=ast.parse((h/(n+'.py')).read_bytes())
    return zlib.decompress(base64.b64decode(next(i.value for i in ast.walk(tree) if isinstance(i,ast.Constant) and isinstance(i.value,bytes)))).decode()
if __name__=='__main__':
    for n in sys.argv[1:]:
        s=unpack(n)
        for line in s.splitlines():
            if line.startswith(('ROW=','SPEC=','BLOB=')):continue
            print(line[:500])

