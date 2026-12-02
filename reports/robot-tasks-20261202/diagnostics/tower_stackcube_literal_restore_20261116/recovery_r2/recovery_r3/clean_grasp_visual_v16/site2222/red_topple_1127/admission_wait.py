from pathlib import Path

here=Path(__file__).resolve().parent
editor=here/'prepare_evaluation.py'
text=editor.read_text('utf8')
anchor="    write('queue_eval_'+group+'.py',queue)"
before="if empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000:\n            assert dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]"
after="if (empty and dispatcher.storage_ok() and shutil.disk_usage(W).free>400000000\n                and dispatcher.admission(dict(row),1,uuid,int(total),int(free),[])[0]):"
assert text.count(anchor)==1
editor.write_text(text.replace(anchor, '    queue=once(queue,'+repr(before)+','+repr(after)+')\n'+anchor),'utf8')

