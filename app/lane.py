from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class LaneResult:
    left_line: tuple[int, int, int, int] | None = None
    right_line: tuple[int, int, int, int] | None = None
    stop_line_y: int | None = None
    crosswalk: bool = False
    lane_confidence: float = 0.0
    crosswalk_confidence: float = 0.0
    stop_line_confidence: float = 0.0

    occluded_markings: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "occluded_markings": self.occluded_markings,
            "left_line": self.left_line,
            "right_line": self.right_line,
            "stop_line_y": self.stop_line_y,
            "crosswalk": self.crosswalk,
            "lane_confidence": float(self.lane_confidence),
            "crosswalk_confidence": float(self.crosswalk_confidence),
            "stop_line_confidence": float(self.stop_line_confidence),
        }


class RoadMarkingDetector:
    """Nhận diện vạch/làn đường nhẹ bằng OpenCV.

    Mục tiêu của module là chạy được trên CPU cùng YOLO realtime. Nó kết hợp:
    - mask màu trắng/vàng;
    - Canny + HoughLinesP cho vạch phân làn;
    - contour ngang để phát hiện vạch dừng / vạch qua đường;
    - làm mượt theo thời gian để overlay video đỡ rung.

    Đây là computer vision hình học, không thay thế lane-segmentation AI chuyên dụng.
    """

    def __init__(self, roi_top: float = 0.42, smoothing: float = 0.72, max_missing_frames: int = 3) -> None:
        self.roi_top = float(np.clip(roi_top, 0.25, 0.75))
        self.smoothing = float(np.clip(smoothing, 0.0, 0.95))
        self._left: np.ndarray | None = None
        self._right: np.ndarray | None = None
        self._stop_y: float | None = None
        self.max_missing_frames = max(0, int(max_missing_frames))
        self._left_missing = 0
        self._right_missing = 0
        self._stop_missing = 0

    def reset(self) -> None:
        self._left = None
        self._right = None
        self._stop_y = None
        self._left_missing = self._right_missing = self._stop_missing = 0

    @staticmethod
    def _line_length(line: tuple[int, int, int, int]) -> float:
        x1, y1, x2, y2 = line
        return float(np.hypot(x2 - x1, y2 - y1))

    @staticmethod
    def _fit_lane_line(
        segments: list[tuple[int, int, int, int]],
        y_bottom: int,
        y_top: int,
    ) -> tuple[int, int, int, int] | None:
        if not segments:
            return None
        xs: list[float] = []
        ys: list[float] = []
        weights: list[float] = []
        for x1, y1, x2, y2 in segments:
            length = max(float(np.hypot(x2 - x1, y2 - y1)), 1.0)
            xs.extend([float(x1), float(x2)])
            ys.extend([float(y1), float(y2)])
            weights.extend([length, length])
        if len(xs) < 4:
            return None
        try:
            # Fit x = a*y + b (ổn định hơn với vạch gần thẳng đứng).
            coeff = np.polyfit(np.asarray(ys), np.asarray(xs), 1, w=np.sqrt(np.asarray(weights)))
            a, b = float(coeff[0]), float(coeff[1])
            xb = int(round(a * y_bottom + b))
            xt = int(round(a * y_top + b))
            return (xb, y_bottom, xt, y_top)
        except Exception:
            return None

    def _smooth_line(
        self,
        current: tuple[int, int, int, int] | None,
        previous: np.ndarray | None,
    ) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
        if current is None:
            if previous is None:
                return None, None
            # Giữ kết quả cũ ngắn hạn để video đỡ chớp.
            rounded = tuple(int(round(v)) for v in previous.tolist())
            return rounded, previous
        arr = np.asarray(current, dtype=np.float32)
        if previous is None:
            smooth = arr
        else:
            alpha = self.smoothing
            smooth = previous * alpha + arr * (1.0 - alpha)
        rounded = tuple(int(round(v)) for v in smooth.tolist())
        return rounded, smooth

    @staticmethod
    def _paint_mask(frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, (0, 0, 175), (179, 65, 255))
        yellow = cv2.inRange(hsv, (20, 90, 160), (40, 255, 255))
        return cv2.bitwise_or(white, yellow)

    @staticmethod
    def _color_edge_mask(frame: np.ndarray) -> np.ndarray:
        # Strong intensity edges alone are not evidence of road paint.
        return cv2.Canny(RoadMarkingDetector._paint_mask(frame), 40, 110)

    @staticmethod
    def _paint_support(mask, line, radius=3):
        x1, y1, x2, y2 = line
        h, w = mask.shape
        xs = np.rint(np.linspace(x1, x2, 40)).astype(int)
        ys = np.rint(np.linspace(y1, y2, 40)).astype(int)
        hits = []
        for x, y in zip(xs, ys):
            if not (0 <= x < w and 0 <= y < h):
                hits.append(False); continue
            hits.append(np.any(mask[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]))
        return float(np.mean(hits))

    def _detect_crosswalk(self, frame: np.ndarray, roi_y: int) -> tuple[bool, float, int | None]:
        h, w = frame.shape[:2]
        lower = frame[max(roi_y, int(h * 0.48)):h]
        if lower.size == 0:
            return False, 0.0, None
        hsv = cv2.cvtColor(lower, cv2.COLOR_BGR2HSV)
        white = cv2.inRange(hsv, np.array([0, 0, 145], np.uint8), np.array([180, 85, 255], np.uint8))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        stripes: list[tuple[int, int, int, int]] = []
        min_w = max(22, int(w * 0.035))
        for c in contours:
            x, y, cw, ch = cv2.boundingRect(c)
            if cw < min_w or ch < 3:
                continue
            aspect = cw / max(ch, 1)
            area_ratio = (cw * ch) / max(w * h, 1)
            if 2.0 <= aspect <= 32.0 and 0.00025 <= area_ratio <= 0.05:
                stripes.append((x, y, cw, ch))
        if len(stripes) < 3:
            return False, min(0.45, len(stripes) * 0.12), None
        stripes.sort(key=lambda r: r[1])
        # Y gần nhau theo chuỗi + vùng x giao nhau đáng kể.
        best_group: list[tuple[int, int, int, int]] = []
        for i in range(len(stripes)):
            group = [stripes[i]]
            for j in range(i + 1, len(stripes)):
                prev = group[-1]
                cur = stripes[j]
                dy = cur[1] - prev[1]
                if dy > max(60, int(h * 0.08)):
                    break
                overlap = max(0, min(prev[0] + prev[2], cur[0] + cur[2]) - max(prev[0], cur[0]))
                if overlap / max(min(prev[2], cur[2]), 1) >= 0.28:
                    group.append(cur)
            if len(group) > len(best_group):
                best_group = group
        count = len(best_group)
        confidence = float(np.clip((count - 2) / 5.0, 0.0, 1.0))
        if count >= 4:
            y_center = int(max(roi_y, int(h * 0.48)) + np.mean([r[1] + r[3] / 2 for r in best_group]))
            return True, max(0.62, confidence), y_center
        return False, confidence, None

    @staticmethod
    def _recover_occluded_markings(segments, allowed):
        """Bridge only two visible, aligned paint edges across an excluded object.

        Gap is an estimate, not directly observed paint; no extrapolation outside
        the two observed pieces. Never use it as a verified stop line.
        """
        h, w = allowed.shape
        tol = max(4., min(h,w)*.012)
        candidates = []
        for i, first in enumerate(segments[:80]):
            a,b = np.asarray(first[:2],float), np.asarray(first[2:],float)
            length = np.linalg.norm(b-a)
            if length < max(22.,w*.045): continue
            u = (b-a)/length
            for second in segments[i+1:80]:
                c,d = np.asarray(second[:2],float), np.asarray(second[2:],float)
                l2 = np.linalg.norm(d-c)
                if l2 < max(22.,w*.045): continue
                if abs(float(np.dot(u,(d-c)/l2))) < .992: continue
                perp=np.array([-u[1],u[0]])
                if max(abs(float(np.dot(c-a,perp))),abs(float(np.dot(d-a,perp)))) > tol: continue
                ts=sorted([float(np.dot(c-a,u)),float(np.dot(d-a,u))])
                if ts[0] > length: lo,hi=length,ts[0]
                elif ts[1] < 0: lo,hi=ts[1],0.
                else: continue
                gap=hi-lo
                if not max(12.,w*.025) <= gap <= min(.42*np.hypot(w,h), 3.*min(length,l2)): continue
                pts=np.rint(a+np.linspace(lo,hi,31)[:,None]*u).astype(int)
                if not all(0<=x<w and 0<=y<h for x,y in pts): continue
                if np.mean([allowed[y,x]==0 for x,y in pts]) < .72: continue
                # Each piece was individually paint-supported before entry.
                # Use the gap endpoints only (not an extrapolated lane).
                ends=tuple(int(v) for v in np.rint(np.r_[a+lo*u,a+hi*u]))
                quality=float(min(length,l2))
                candidates.append((quality,ends))
        out=[]
        for _,gap in sorted(candidates,reverse=True):
            mid=np.mean(np.asarray(gap).reshape(2,2),axis=0)
            if any(np.linalg.norm(mid-np.mean(np.asarray(x['gap']).reshape(2,2),axis=0))<3*tol for x in out): continue
            out.append({'gap':gap,'status':'inferred_from_visible_paint'})
            if len(out)>=4: break
        return out

    @staticmethod
    def contact_candidates(markings, vehicles, shape):
        """Approximate road contact with bottom-center, not whole box overlap."""
        h,w=shape[:2]; out=[]
        for box in vehicles:
            x1,y1,x2,y2=map(float,box)
            if y2 >= h-2 or x2<=x1 or y2<=y1: continue
            point=np.array([(x1+x2)*.5,y2],float)
            for entry in markings:
                a,b=np.asarray(entry['gap'],float).reshape(2,2); d=b-a
                denom=float(np.dot(d,d))
                if denom<=0: continue
                t=float(np.dot(point-a,d)/denom)
                if not 0<=t<=1: continue
                distance=float(np.linalg.norm(point-(a+t*d)))
                if distance<=max(5.,min(14.,(y2-y1)*.04)):
                    out.append(tuple(map(int,box))); break
        return out

    def detect(self, frame: np.ndarray, exclude_boxes=()) -> LaneResult:
        if frame is None or frame.size == 0:
            return LaneResult()
        h, w = frame.shape[:2]
        roi_y = int(h * self.roi_top)
        paint = self._paint_mask(frame)
        allowed = np.full((h, w), 255, dtype=np.uint8)
        for box in exclude_boxes:
            x1,y1,x2,y2 = map(int, box)
            pad = max(4, int(min(w,h)*.012))
            xa,ya=max(0,x1-pad),max(0,y1-pad)
            xb,yb=min(w,x2+pad),min(h,y2+pad)
            if xb>xa and yb>ya: allowed[ya:yb,xa:xb] = 0
        edge = cv2.bitwise_and(self._color_edge_mask(frame), allowed)
        paint = cv2.bitwise_and(paint, allowed)
        mask = np.zeros_like(edge)
        # Hình thang tập trung mặt đường nhưng đủ rộng cho camera cố định/góc chéo.
        poly = np.array([[
            (int(w * 0.04), h - 1),
            (int(w * 0.96), h - 1),
            (int(w * 0.72), roi_y),
            (int(w * 0.28), roi_y),
        ]], dtype=np.int32)
        cv2.fillPoly(mask, poly, 255)
        roi = cv2.bitwise_and(edge, mask)

        min_len = max(30, int(w * 0.045))
        lines = cv2.HoughLinesP(
            roi,
            1,
            np.pi / 180,
            threshold=max(22, int(w * 0.018)),
            minLineLength=min_len,
            maxLineGap=max(18, int(w * 0.025)),
        )

        left_segments: list[tuple[int, int, int, int]] = []
        right_segments: list[tuple[int, int, int, int]] = []
        horizontal: list[tuple[int, int, int, int]] = []
        supported_segments = []
        if lines is not None:
            for raw in lines[:, 0, :]:
                x1, y1, x2, y2 = map(int, raw)
                dx, dy = x2 - x1, y2 - y1
                length = float(np.hypot(dx, dy))
                if length < min_len or self._paint_support(paint, (x1,y1,x2,y2)) < .80:
                    continue
                supported_segments.append((x1,y1,x2,y2))
                angle = abs(float(np.degrees(np.arctan2(dy, dx))))
                angle = min(angle, 180.0-angle)
                if angle <= 12.0:
                    if length >= w * 0.16 and max(y1, y2) >= int(h * 0.58):
                        horizontal.append((x1, y1, x2, y2))
                    continue
                if not (24.0 <= angle <= 82.0):
                    continue
                # slope theo ảnh: trái thường âm, phải thường dương.
                slope = dy / max(abs(dx), 1e-6)
                mx = (x1 + x2) / 2.0
                if dx == 0:
                    # Gần thẳng đứng: phân bên theo vị trí.
                    if mx < w * 0.50:
                        left_segments.append((x1, y1, x2, y2))
                    else:
                        right_segments.append((x1, y1, x2, y2))
                elif (dy / dx) < -0.30 and mx < w * 0.63:
                    left_segments.append((x1, y1, x2, y2))
                elif (dy / dx) > 0.30 and mx > w * 0.37:
                    right_segments.append((x1, y1, x2, y2))

        y_bottom = h - 1
        y_top = max(roi_y, int(h * 0.52))
        left = self._fit_lane_line(left_segments, y_bottom, y_top)
        right = self._fit_lane_line(right_segments, y_bottom, y_top)
        # Never display a lane indefinitely after the current camera view loses it.
        for side, current in (("left", left), ("right", right)):
            count_attr = f"_{side}_missing"
            prior_attr = f"_{side}"
            if current is None:
                misses = getattr(self, count_attr) + 1
                setattr(self, count_attr, misses)
                if misses > self.max_missing_frames:
                    setattr(self, prior_attr, None)
            else:
                setattr(self, count_attr, 0)
        left, self._left = self._smooth_line(left, self._left)
        right, self._right = self._smooth_line(right, self._right)

        stop_y: int | None = None
        stop_conf = 0.0
        # V44: không gọi một đường ngang bất kỳ là vạch dừng. Yêu cầu
        # ít nhất 2 cạnh ngang gần nhau theo vị trí và độ dài đáng kể;
        # ảnh tĩnh/góc xiên vẫn có thể không đủ chứng cứ => UNKNOWN.
        candidates = [line for line in horizontal
                      if self._line_length(line) >= w*.31 and
                      min(line[0],line[2]) <= w*.55 <= max(line[0],line[2])]
        candidates.sort(key=lambda l:(l[1]+l[3])/2.)
        for i, first in enumerate(candidates):
            for second in candidates[i+1:]:
                ya=(first[1]+first[3])*.5;yb=(second[1]+second[3])*.5
                dy=yb-ya
                if dy>max(18,h*.04):break
                if 3<=dy<=max(18,h*.04):
                    xa=max(min(first[0],first[2]),min(second[0],second[2]))
                    xb=min(max(first[0],first[2]),max(second[0],second[2]))
                    if xb-xa < w*.25:
                        continue
                    if self._paint_support(paint, (xa,int((ya+yb)/2),xb,int((ya+yb)/2)),radius=0) < .80:
                        continue
                    stop_y=int(round((ya+yb)*.5))
                    stop_conf=min(.85,.58+.18*min(self._line_length(first),self._line_length(second))/w)
                    break
            if stop_y is not None:break
        if stop_y is not None:
            if self._stop_y is None:self._stop_y=float(stop_y)
            else:self._stop_y=self._stop_y*self.smoothing+stop_y*(1.0-self.smoothing)
            stop_y=int(round(self._stop_y))

        if stop_y is None:
            self._stop_missing += 1
            if self._stop_missing > self.max_missing_frames:
                self._stop_y = None
        else:
            self._stop_missing = 0

        clean = cv2.bitwise_and(frame, frame, mask=allowed)
        crosswalk, cross_conf, cross_y = self._detect_crosswalk(clean, roi_y)
        # Zebra crossing is a distinct class of marking, NOT a stop line.
        # Do not invent a stop line merely because crosswalk stripes were found.

        segment_strength = min(1.0, (len(left_segments) + len(right_segments)) / 12.0)
        geometry_ok = False
        if left is not None and right is not None:
            lb,lt=left[0],left[2]; rb,rt=right[0],right[2]
            wb,wt=rb-lb,rt-lt
            # Hai đường phải không giao nhau trong ROI, khoảng cách hợp lý,
            # biên dưới rộng hơn biên trên (phép chiếu phối cảnh thường gặp).
            geometry_ok=(wb>max(50,w*.12) and wb<w*.92 and
                         wt>max(12,w*.035) and wt < wb*1.05 and
                         0<=lb<w and 0<=rb<w and -w*.15<lt<w*1.15 and -w*.15<rt<w*1.15)
        if geometry_ok:
            geometry_ok = (bool(left_segments) and bool(right_segments) and
                           self._paint_support(paint,left) >= .45 and
                           self._paint_support(paint,right) >= .45)
        if not geometry_ok:
            # Không vẽ khung màu hoặc khẳng định LANE 100% khi hình học chưa hợp lệ.
            left=right=None
        lane_conf = float(min(.91,segment_strength*.68+.23)) if geometry_ok else 0.0
        occluded = self._recover_occluded_markings(supported_segments, allowed)
        return LaneResult(left, right, stop_y, crosswalk, lane_conf, cross_conf, stop_conf, occluded)

    def draw(self, frame: np.ndarray, result: LaneResult | None = None) -> tuple[np.ndarray, LaneResult]:
        result = result or self.detect(frame)
        annotated = frame.copy()
        overlay = annotated.copy()
        h, w = annotated.shape[:2]

        # Làn dự kiến giữa hai biên.
        if result.left_line is not None and result.right_line is not None:
            lx1, ly1, lx2, ly2 = result.left_line
            rx1, ry1, rx2, ry2 = result.right_line
            polygon = np.array([[(lx1, ly1), (lx2, ly2), (rx2, ry2), (rx1, ry1)]], dtype=np.int32)
            cv2.fillPoly(overlay, polygon, (65, 145, 70))
            annotated = cv2.addWeighted(overlay, 0.14, annotated, 0.86, 0)

        if result.left_line is not None:
            cv2.line(annotated, result.left_line[:2], result.left_line[2:], (50, 225, 255), 4, cv2.LINE_AA)
        if result.right_line is not None:
            cv2.line(annotated, result.right_line[:2], result.right_line[2:], (50, 225, 255), 4, cv2.LINE_AA)
        if result.stop_line_y is not None:
            y = int(np.clip(result.stop_line_y, 0, h - 1))
            cv2.line(annotated, (int(w * 0.12), y), (int(w * 0.88), y), (0, 80, 255), 3, cv2.LINE_AA)
            cv2.putText(annotated, "VACH NGANG NGHI VAN", (int(w * 0.12), max(22, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 80, 255), 2, cv2.LINE_AA)
        if result.crosswalk:
            cv2.putText(annotated, "VACH QUA DUONG", (18, max(32, int(h * 0.48))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 230, 70), 2, cv2.LINE_AA)

        for marking in result.occluded_markings:
            a,b=np.asarray(marking['gap'],float).reshape(2,2)
            n=max(1,int(np.linalg.norm(b-a)/14))
            for i in range(n):
                start=tuple(np.rint(a+(b-a)*(i/n)).astype(int))
                end=tuple(np.rint(a+(b-a)*((i+.55)/n)).astype(int))
                cv2.line(annotated,start,end,(255,200,60),2,cv2.LINE_AA)
            cv2.putText(annotated,"VACH BI CHE - SUY RA",tuple(np.rint(a).astype(int)),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,200,60),1,cv2.LINE_AA)
        if result.lane_confidence > 0:
            cv2.putText(annotated, "VACH LAN - UNG VIEN", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (50, 225, 255), 2, cv2.LINE_AA)
        return annotated, result
