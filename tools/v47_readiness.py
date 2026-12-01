"""Read-only source/model readiness (no untrusted weight execution)."""
from pathlib import Path
import json
from app.config import ROOT_DIR, get_app_settings

def main():
    s=get_app_settings()
    candidates={
        'vehicle_model': ROOT_DIR/str(s.get('model','yolo11s.pt')),
        'headwear_model': ROOT_DIR/str(s.get('violation_helmet_model','models/helmet.pt')),
        'phone_use_model': ROOT_DIR/str(s.get('phone_use_model','models/phone_use.pt')),
        'local_plate_model': ROOT_DIR/str(s.get('anpr_local_model','models/vn_license_plate.pt')),
        'plate_fallback_model': ROOT_DIR/'models/license_plate_detector.pt',
    }
    checks={name:{'path':str(p),'exists':p.is_file(),
                  'size_mb':round(p.stat().st_size/1024**2,2) if p.is_file() else None}
            for name,p in candidates.items()}
    checks['notes']='File existence only, NOT a model-load, accuracy, or GPU test. Plate model may download on first use.'
    print(json.dumps(checks,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
