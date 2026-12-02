import ast,base64,zlib
from pathlib import Path
h=Path(__file__).resolve().parent
p=h/'preserve22.py';src=p.read_text('utf8')
old=next(x.value for x in ast.walk(ast.parse(src)) if isinstance(x,ast.Constant) and isinstance(x.value,bytes))
s=zlib.decompress(base64.b64decode(old)).decode()
target="    if not (upper or ev['success'] or grip or lift or lower or sampled):"
s=s.replace(target,"""    red_grip=ev['physical_quality_counts']['grasp3_counts'][0]
    red_lift=ev['physical_quality_counts']['stable_lift4cm10_counts'][0]
    first_red=(red_lift and not (folder/'first_red_lift.json').is_file()) or (red_grip and not (folder/'first_red_grip.json').is_file())
    if not (upper or ev['success'] or grip or lift or lower or sampled or first_red):""")
s=s.replace("('first_lower',lower)]","('first_lower',lower),('first_red_lift',red_lift),('first_red_grip',red_grip)]")
s=s.replace('lower10=lower,','lower10=lower,red_grip=red_grip,red_lift=red_lift,')
compile(s,'preserve','exec')
p.write_text(src.replace(repr(old),repr(base64.b64encode(zlib.compress(s.encode())))),'utf8')

