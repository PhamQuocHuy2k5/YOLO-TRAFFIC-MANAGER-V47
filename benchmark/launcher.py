"""Interactive launcher for Windows; paths are arguments, not shell expressions."""
import json, subprocess, sys
from pathlib import Path

def ask(prompt,default=None):
    x=input(prompt+(f' [{default}]' if default else '')+': ').strip().strip('"')
    return x or default or ''

def main():
    print('=== YOLO TRAFFIC MANAGER - AI BENCHMARK ===')
    print('Use a real labeled COCO dataset. See BENCHMARK_README.md for sources.')
    ann=ask('COCO annotation JSON path'); imgs=ask('Image folder (relative filenames in JSON)')
    if not ann or not imgs:raise SystemExit('Missing dataset. No metrics generated.')
    data=json.loads(Path(ann).read_text(encoding='utf-8-sig'));print('Dataset category names:', ', '.join(str(c['name']) for c in data['categories']))
    dataset=ask('Dataset name','VDTSE'); split=ask('Split: val for comparison, test for locked settings','val')
    classes=ask('Evaluated class names, comma separated (must be annotated)','bicycle,motorcycle,car,bus,truck')
    mapping=ask('Class remapping JSON path (optional)')
    models=ask('Model checkpoint(s), comma separated','yolo11n.pt,yolo11s.pt' if split=='val' else 'yolo11s.pt').split(',')
    sizes=ask('Input sizes, space separated','640' if split=='test' else '640 768').split()
    device=ask('Device: auto, cpu, 0','auto'); conf=ask('Fixed confidence for P/R/F1','0.38')
    if split=='test' and (len(models)!=1 or len(sizes)!=1):
        raise SystemExit('Lock exactly one model and size before final test. Use val to compare candidates.')
    cmd=[sys.executable,'-m','benchmark.run','--annotations',ann,'--images',imgs,'--dataset',dataset,'--split',split,'--classes',classes,'--models',*[m.strip() for m in models],'--sizes',*sizes,'--device',device,'--confidence',conf]
    if mapping:cmd+=['--mapping',mapping]
    raise SystemExit(subprocess.call(cmd))
if __name__=='__main__':main()
