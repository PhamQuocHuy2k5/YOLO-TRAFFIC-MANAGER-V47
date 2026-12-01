import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from app.dashboard_state import session_totals, crossing_count, video_status, preview_size, plate_rows, count_method

GUI = Path(__file__).parent / 'app/gui.py'
SOURCE = GUI.read_text(encoding='utf-8')
TREE = ast.parse(SOURCE)

class DashboardTests(unittest.TestCase):
    def test_people_not_counted_as_vehicles(self):
        self.assertEqual(session_totals({'Ô tô': 5, 'Xe máy': 12, 'Xe tải': 3, 'Xe buýt': 1, 'Xe đạp': 2, 'Người': 4}), (23, 4))

    def test_crossings_separate_from_tracks(self):
        self.assertEqual(crossing_count({'total_counted': 27, 'direction_counts': {'A→B': 3, 'B→A': 2}}), 5)
        self.assertEqual(crossing_count({'total_counted': 27}), 0)
        self.assertEqual(crossing_count({'crossing_events_count': 0, 'direction_counts': {'A→B': 3}}), 0)

    def test_video_completion_uses_final_metadata(self):
        self.assertEqual(video_status({'processed_seconds': 12, 'duration_seconds': 30, 'inference_fps': 8.25}, 'video'), '00:12 / 00:30 • FPS: 8.2')
        self.assertEqual(video_status({}, 'image'), 'Ảnh • Kết quả xử lý')
        self.assertEqual(video_status({'fps': 7}, 'camera'), 'Camera • FPS: 7.0')

    def test_fit_respects_aspect_and_dpi(self):
        self.assertEqual(preview_size((1920,1080),(968,548)), (960,540))
        self.assertEqual(preview_size((1920,1080),(968,548),1.5), (640,360))
        self.assertIsNone(preview_size((1920,1080),(1,1)))
        self.assertEqual(preview_size((100,200),(500,408)), (200,400))

    def test_plate_rows_no_historical_or_invented_values(self):
        self.assertEqual(plate_rows([]), [])
        self.assertEqual(plate_rows([{'plate_text':'65A-123.45','track_id':5,'vehicle_type':'Ô tô','plate_color':'Trắng','ocr_confidence':.55}]), [('65A-123.45','Ô tô','Trắng','5','55%')])
        self.assertEqual(plate_rows([{}]), [('Không đọc được','Chưa rõ','Không rõ','—','—')])

    def test_camera_count_method_not_misrepresented(self):
        self.assertEqual(count_method({'counting_enabled':True},'camera'), 'camera_line_crossing')
        self.assertEqual(count_method({'counting_enabled':True},'video'), 'unique_tracks')
        self.assertEqual(count_method({'method':'max_concurrent_fallback'},'video'), 'max_concurrent_fallback')

    def test_fixed_home_layout_static(self):
        home = next(n for n in ast.walk(TREE) if isinstance(n,ast.FunctionDef) and n.name=='_create_home_page')
        src=ast.get_source_segment(SOURCE,home)
        self.assertNotIn('CTkScrollableFrame',src)
        self.assertIn('page.grid_rowconfigure(1, weight=1)',src)
        self.assertIn('self.home_plate_tree = ttk.Treeview',src)
        self.assertIn('self.home_stop_btn',src)
        self.assertIn('self.helmet_var',src)

    def test_completion_callback_no_unbound_variables(self):
        # Run just the actual method with stand-in widgets, not a real Tk or AI session.
        method=next(n for n in ast.walk(TREE) if isinstance(n,ast.FunctionDef) and n.name=='_finish_detection')
        scope={'GREEN':'green','RED':'red','YELLOW':'yellow','session_totals':session_totals,'video_status':video_status,'count_method':count_method,'messagebox':Mock()}
        exec(compile(ast.Module(body=[method],type_ignores=[]),str(GUI),'exec'),scope)
        obj=Mock()
        obj.current_source_type='video'
        obj.video_stop_event.is_set.return_value=False
        obj.detector=SimpleNamespace(last_analytics={'processed_seconds':12,'duration_seconds':30,'inference_fps':8,'method':'unique_tracks'},last_plates=[])
        obj._format_summary.return_value='Summary'
        scope['_finish_detection'](obj,None,{'Ô tô':{'count':5},'Người':{'count':4}},'ok',True)
        obj.home_video_info.configure.assert_called_with(text='00:12 / 00:30 • FPS: 8.0')
        obj._update_home_plates.assert_called_once_with([])
        obj.refresh_home_dashboard.assert_called_once()
        self.assertIn('5 phương tiện • 4 người',obj.home_log.configure.call_args.kwargs['text'])

if __name__ == '__main__':
    unittest.main()
