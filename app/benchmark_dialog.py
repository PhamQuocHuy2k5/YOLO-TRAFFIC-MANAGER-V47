"""Desktop launcher for the existing offline benchmark, no synthetic metrics."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

ROOT = Path(__file__).resolve().parents[1]


def build_command(values, output, check=False):
    ann, imgs = Path(values['annotations']), Path(values['images'])
    if not ann.is_file() or not imgs.is_dir():
        raise ValueError('Chọn file nhãn COCO JSON và thư mục ảnh thật.')
    models = [x.strip() for x in values['models'].split(',') if x.strip()]
    sizes = [int(x) for x in values['sizes'].split()]
    if not models or not sizes or any(x < 320 or x % 32 for x in sizes):
        raise ValueError('Cần model và kích thước ảnh là bội số 32, tối thiểu 320.')
    if values['split'] == 'test' and (len(models) != 1 or len(sizes) != 1):
        raise ValueError('Tập test chỉ dùng một cấu hình đã chốt từ validation.')
    if not values['dataset'].strip() or not values['classes'].strip():
        raise ValueError('Nhập tên dataset và các lớp có nhãn đầy đủ.')
    if not .001 <= float(values['confidence']) <= 1:
        raise ValueError('Confidence phải nằm trong [0.001, 1].')
    cmd = [sys.executable, '-u', '-m', 'benchmark.run', '--annotations', str(ann.resolve()), '--images', str(imgs.resolve()), '--dataset', values['dataset'], '--split', values['split'], '--classes', values['classes'], '--models', *models, '--sizes', *map(str,sizes), '--device', values['device'], '--confidence', values['confidence'], '--output', str(output)]
    if values['mapping'].strip():
        mapping = Path(values['mapping'])
        if not mapping.is_file(): raise ValueError('Không tìm thấy file ánh xạ lớp.')
        cmd += ['--mapping', str(mapping.resolve())]
    if check: cmd.append('--check-only')
    return cmd


class BenchmarkDialog(tk.Toplevel):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.title('Đánh giá AI — YOLO Traffic Manager')
        self.geometry('920x690'); self.minsize(760, 580)
        self.configure(bg='#091a30')
        self.protocol('WM_DELETE_WINDOW', self.close)
        self.process = None; self.log_file = None; self.log_path = None; self.offset = 0
        self.output = ROOT/'outputs'/'benchmark'; self.result_dir = None; self.check_only = False
        self.columnconfigure(1, weight=1); self.rowconfigure(12, weight=1)
        self.fields = {}
        tk.Label(self,text='ĐÁNH GIÁ ĐỊNH LƯỢNG AI',bg='#091a30',fg='white',font=('Segoe UI',16,'bold')).grid(row=0,column=0,columnspan=3,sticky='w',padx=16,pady=(12,6))
        fields=[('annotations','Nhãn COCO JSON',''),('images','Thư mục ảnh',''),('dataset','Tên dataset',''),('split','Tập dữ liệu','val'),('classes','Lớp có nhãn','bicycle,motorcycle,car,bus,truck'),('mapping','Ánh xạ lớp (tùy chọn)',''),('models','Model (cách nhau dấu phẩy)','yolo11n.pt,yolo11s.pt'),('sizes','Kích thước ảnh','640 768'),('device','Thiết bị','auto'),('confidence','Confidence','0.38')]
        for row,(key,label,default) in enumerate(fields,1):
            tk.Label(self,text=label,bg='#091a30',fg='#d9e9fa',anchor='w').grid(row=row,column=0,sticky='w',padx=16,pady=3)
            var=tk.StringVar(value=default); self.fields[key]=var
            if key in ('split','device'):
                w=ttk.Combobox(self,textvariable=var,values=('val','test') if key=='split' else ('auto','cpu','0'),state='readonly')
            else: w=ttk.Entry(self,textvariable=var)
            w.grid(row=row,column=1,sticky='ew',padx=4,pady=3)
            if key in ('annotations','images','mapping'):
                ttk.Button(self,text='Chọn...',command=lambda k=key:self.pick(k)).grid(row=row,column=2,padx=12)
        bar=tk.Frame(self,bg='#091a30'); bar.grid(row=11,column=0,columnspan=3,sticky='ew',padx=16,pady=7)
        self.check_btn=ttk.Button(bar,text='Kiểm tra dataset',command=lambda:self.start(True)); self.check_btn.pack(side='left',padx=3)
        self.run_btn=ttk.Button(bar,text='Bắt đầu đánh giá',command=lambda:self.start(False)); self.run_btn.pack(side='left',padx=3)
        self.stop_btn=ttk.Button(bar,text='Dừng',command=self.stop,state='disabled'); self.stop_btn.pack(side='left',padx=3)
        self.open_btn=ttk.Button(bar,text='Mở kết quả',command=self.open_result,state='disabled'); self.open_btn.pack(side='right')
        self.log=tk.Text(self,bg='#071323',fg='#d9e9fa',font=('Consolas',10),height=8,wrap='word',state='disabled'); self.log.grid(row=12,column=0,columnspan=3,sticky='nsew',padx=16,pady=(0,7))
        tk.Label(self,text='Chỉ đánh giá detector trên dữ liệu có nhãn. Không có dataset = không có số liệu.',bg='#091a30',fg='#a8c5dd').grid(row=13,column=0,columnspan=3,sticky='w',padx=16,pady=(0,10))
        self.append('Chọn dữ liệu thật; kiểm tra dataset trước khi chạy. Tập val dùng so sánh, test dùng cấu hình đã chốt.\n')

    def pick(self,key):
        path=filedialog.askdirectory(parent=self) if key=='images' else filedialog.askopenfilename(parent=self,filetypes=[('JSON','*.json')])
        if path:self.fields[key].set(path)

    def append(self,text):
        self.log.configure(state='normal'); self.log.insert('end',text); self.log.see('end'); self.log.configure(state='disabled')

    def running(self):return self.process is not None and self.process.poll() is None

    def start(self,check):
        if self.running():return
        if self.owner._processing_active:
            messagebox.showwarning('Đang nhận diện','Dừng nhận diện trước khi benchmark.',parent=self); return
        try:
            cmd=build_command({k:v.get() for k,v in self.fields.items()},self.output,check)
            self.result_dir=None; self.open_btn.configure(state='disabled'); self.check_only=check
            self.log_file=tempfile.NamedTemporaryFile(prefix='hp_benchmark_',suffix='.log',delete=False)
            self.log_path=Path(self.log_file.name); self.offset=0
            self.process=subprocess.Popen(cmd,cwd=ROOT,stdout=self.log_file,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONIOENCODING':'utf-8'},creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            self.log_file.close(); self.log_file=None
        except Exception as exc:
            if self.log_file:self.log_file.close(); self.log_file=None
            if self.log_path:self.log_path.unlink(missing_ok=True); self.log_path=None
            messagebox.showerror('Không thể bắt đầu',str(exc),parent=self);return
        self.check_btn.configure(state='disabled'); self.run_btn.configure(state='disabled'); self.stop_btn.configure(state='normal')
        self.append('\n--- '+('Kiểm tra dataset' if check else 'Benchmark')+' ---\n'); self.after(250,self.poll)

    def poll(self):
        if self.log_path:
            with self.log_path.open('rb') as f:
                f.seek(self.offset); data=f.read(); self.offset=f.tell()
            if data:self.append(data.decode('utf-8',errors='replace'))
        if self.running():self.after(250,self.poll);return
        code=self.process.returncode
        if code==0 and not self.check_only and self.log_path:
            for line in self.log_path.read_text(encoding='utf-8',errors='replace').splitlines():
                if line.startswith('Saved: '):self.result_dir=Path(line[7:])
            if self.result_dir and all((self.result_dir/f).is_file() for f in ('metrics.json','benchmark.xlsx','predictions.json','per_class.csv')):
                self.open_btn.configure(state='normal')
                try:
                    report=json.loads((self.result_dir/'metrics.json').read_text(encoding='utf-8'))
                    for run in report['runs']:
                        self.append(f"\n{run['profile']}: Precision {run['precision']:.2%} | Recall {run['recall']:.2%} | F1 {run['f1']:.2%} | mAP50 {run['map50']:.2%} | mAP50:95 {run['map50_95']:.2%}\n")
                except Exception as exc:self.append(f'\nKhông đọc được tóm tắt: {exc}\n')
            else:self.append('\nThiếu tệp kết quả; không nghiệm thu.\n')
        self.append('\n'+('Đã kết thúc.' if code==0 else f'Không hoàn thành (exit {code}). Không dùng số liệu dở dang.')+'\n')
        if self.log_path:self.log_path.unlink(missing_ok=True);self.log_path=None
        self.check_btn.configure(state='normal');self.run_btn.configure(state='normal');self.stop_btn.configure(state='disabled')

    def stop(self):
        if self.running():self.process.terminate();self.append('\nĐã yêu cầu dừng.\n')

    def open_result(self):
        if self.result_dir and self.result_dir.is_dir():
            if os.name=='nt':os.startfile(str(self.result_dir))
            else:subprocess.Popen(['xdg-open',str(self.result_dir)])

    def close(self):
        if self.process is not None and (self.running() or self.log_path is not None):
            messagebox.showinfo('Benchmark','Dừng và chờ chương trình kết thúc trước khi đóng.',parent=self);return
        self.destroy()
