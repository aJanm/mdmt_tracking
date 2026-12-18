# _*_ coding: utf-8 _*_
# @Time    :2022/12/7 16:38
# @Author  :LiuZhihao
# @File    :common.py

import numpy as np
import cv2
import xml.etree.ElementTree as ET
import torch
# from matching_pure import matching, calculate_cent_corner_pst

# ===================== Patched (v2) helpers: one-to-one cross-view association + safe ID set =====================

def _as_xyxy(b):
    # b: (4,) -> x1,y1,x2,y2
    return float(b[0]), float(b[1]), float(b[2]), float(b[3])

def _bbox_iou_xyxy(a, b):
    # a,b: (4,) xyxy
    ax1, ay1, ax2, ay2 = _as_xyxy(a)
    bx1, by1, bx2, by2 = _as_xyxy(b)
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    iw = max(0.0, inter_x2 - inter_x1)
    ih = max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-9 else 0.0

def _bbox_center_xyxy(b):
    x1, y1, x2, y2 = _as_xyxy(b)
    return (x1 + x2) * 0.5, (y1 + y2) * 0.5

def _coid_add(coid, v):
    # support list or set
    if coid is None:
        return
    try:
        coid.add(int(v))
    except Exception:
        coid.append(int(v))

def _greedy_one2one(candidates, n_src, n_tgt):
    """Greedy one-to-one assignment.
    candidates: list of (score, i_src, i_tgt), higher is better.
    returns list of (i_src, i_tgt, score)
    """
    used_s = set()
    used_t = set()
    out = []
    for score, i_s, i_t in sorted(candidates, key=lambda x: x[0], reverse=True):
        if i_s in used_s or i_t in used_t:
            continue
        used_s.add(i_s); used_t.add(i_t)
        out.append((i_s, i_t, score))
    return out

def _build_proj_bboxes(dst_corner, img_w, img_h):
    """From perspectiveTransformed corner points (2 per object), build projected bboxes and validity.

    Robustness:
    - If img_w/img_h is None (unknown image size), skip boundary checks (avoid None comparisons).
    - Always validate bbox geometry (finite coords, positive area).
    """
    proj_bboxes = []
    valid = []

    use_bounds = (img_w is not None) and (img_h is not None)
    if use_bounds:
        img_w = float(img_w)
        img_h = float(img_h)

    for ii in range(len(dst_corner) // 2):
        x1 = float(min(dst_corner[ii * 2, 0, 0], dst_corner[ii * 2 + 1, 0, 0]))
        x2 = float(max(dst_corner[ii * 2, 0, 0], dst_corner[ii * 2 + 1, 0, 0]))
        y1 = float(min(dst_corner[ii * 2, 0, 1], dst_corner[ii * 2 + 1, 0, 1]))
        y2 = float(max(dst_corner[ii * 2, 0, 1], dst_corner[ii * 2 + 1, 0, 1]))
        proj_bboxes.append([x1, y1, x2, y2])

        geom_ok = np.isfinite([x1, y1, x2, y2]).all() and (x2 > x1) and (y2 > y1)
        if not geom_ok:
            valid.append(False)
            continue

        if use_bounds:
            # allow small out-of-bound but reject totally outside
            is_valid = not (x1 > img_w or x2 < 0.0 or y1 > img_h or y2 < 0.0)
        else:
            is_valid = True

        valid.append(bool(is_valid))

    return np.array(proj_bboxes, dtype=np.float32), valid


def all_nms(dets, thresh):
    x1 = dets[:, 1]  # xmin
    y1 = dets[:, 2]  # ymin
    x2 = dets[:, 3]  # xmax
    y2 = dets[:, 4]  # ymax
    scores = dets[:, 5]  # confidence

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)  # 每个boundingbox的面积
    order = scores.argsort()[::-1]  # boundingbox的置信度排序
    keep = np.array([])  # 用来保存最后留下来的boundingbox
    while order.size > 0:
        i = order[0]  # 置信度最高的boundingbox的index
        if keep.size == 0:
            keep = np.array([dets[i]])
        else:
            keep = np.append(keep, [dets[i]], axis=0)  # # 添加本次置信度最高的boundingbox的index

        # 当前bbox和剩下bbox之间的交叉区域
        # 选择大于x1,y1和小于x2,y2的区域
        xx1 = np.maximum(x1[i], x1[order[1:]])  # 交叉区域的左上角的横坐标
        yy1 = np.maximum(y1[i], y1[order[1:]])  # 交叉区域的左上角的纵坐标
        xx2 = np.minimum(x2[i], x2[order[1:]])  # 交叉区域右下角的横坐标
        yy2 = np.minimum(y2[i], y2[order[1:]])  # 交叉区域右下角的纵坐标

        # 当前bbox和其他剩下bbox之间交叉区域的面积
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h

        # 交叉区域面积 / (bbox + 某区域面积 - 交叉区域面积)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        # 保留交集小于一定阈值的boundingbox
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]

    return keep


def read_xml_r(xml_file1, i):
    # 读取xml文件
    root1 = ET.parse(xml_file1).getroot()  # xml文件根
    track_all = root1.findall('track')
    # 初始化box及其对应的ids
    bboxes1 = []
    ids = []
    id = 0
    for track in track_all:
        id_label = int(track.attrib['id'])
        # label = int(category[track.attrib['label']])
        boxes = track.findall('box')
        shape = [1080, 1920]
        for box in boxes:
            # print(box.attrib['frame'])
            if int(box.attrib['frame']) == i:
                xtl = int(box.attrib['xtl'])
                ytl = int(box.attrib['ytl'])
                xbr = int(box.attrib['xbr'])
                ybr = int(box.attrib['ybr'])
                outside = int(box.attrib['outside'])
                occluded = int(box.attrib['occluded'])
                centx1 = int((xtl + xbr) / 2)
                centy1 = int((ytl + ybr) / 2)
                #
                if outside == 1 or xtl <= 10 and ytl <= 10 or xbr >= shape[1] - 0 and ytl <= 0 \
                        or xtl <= 10 and ybr >= shape[0] - 10 or xbr >= shape[1] - 10 and ybr >= shape[0] - 10:
                    break
                # cv2.rectangle(image1, (xtl, ytl), (xbr, ybr), (0, 0, 255), 2)
                # cv2.putText(image1, str(id), (xtl, ybr), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 2)
                # cv2.imshow("jj", image1)
                # cv2.waitKey(10)
                confidence = 0.99
                bboxes1.append([xtl, ytl, xbr, ybr, 1])
                ids.append(id_label)
                id += 1
                break
    bboxes1 = torch.tensor(bboxes1, dtype=torch.long)
    ids = torch.tensor(ids, dtype=torch.long)
    labels = torch.zeros_like(ids)
    return bboxes1, ids, labels


def calculate_cent_corner_pst(img1, result1):
    cent_allclass = []
    corner_allclass = []

    # for calss_num, result in enumerate(result1):
    center_pst = np.array([])
    corner_pst = np.array([])
    for dots in result1:
        # print("dots:", dots)
        x1 = dots[1]
        y1 = dots[2]
        x2 = dots[3]
        y2 = dots[4]
        centx = (x1 + x2) / 2
        centy = (y1 + y2) / 2
        # 收集检测结果的中点和角点
        if center_pst.size == 0:
            center_pst = np.array([[centx, centy]])
        else:
            center_pst = np.append(center_pst, [[centx, centy]], axis=0)  # 前缀pst=和axis = 0一定要有!!!!!!!!!!
        if corner_pst.size == 0:
            corner_pst = np.array([[x1, y1],
                                   [x2, y2]])
        else:
            corner_pst = np.append(corner_pst, [[x1, y1], [x2, y2]], axis=0)  # 前缀pst=和axis = 0一定要有!!!!!!!!!!
        # cv2.rectangle(img1, (int(x1), int(y1)), (int(x2), int(y2)), (255, 33, 32), 5)
    # center_pst = center_pst.reshape(-1, 2).astype(np.float32)
    # corner_pst = corner_pst.reshape(-1,  2).astype(np.float32)

    # cent_allclass.append(center_pst)
    # corner_allclass.append(corner_pst)
    # cv2.imshow("img1", img1)
    # cv2.waitKey(100)

    return center_pst, corner_pst


# 遍历两个trackbox,统计同ID:
def get_matched_ids_frame1(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2):
    matched_ids_cache = []
    pts_src = []
    pts_dst = []
    for m, dots in enumerate(track_bboxes):
        trac_id = dots[0]
        # A_max_id = trac_id if A_max_id<trac_id else A_max_id
        for n, dots2 in enumerate(track_bboxes2):
            trac2_id = dots2[0]
            # B_max_id = trac2_id if B_max_id<trac2_id else B_max_id
            if trac_id == trac2_id:
                # cv2.circle(image1, (int(cent_allclass[m][0]), int(cent_allclass[m][1])), 30, (0, 345, 255))
                # cv2.imshow('img', image1)
                # cv2.waitKey(100)
                # cv2.circle(image2, (int(cent_allclass2[n][0]), int(cent_allclass2[n][1])), 30, (54, 0, 255))
                # cv2.imshow('img2', image2)
                # cv2.waitKey(10)
                # 将匹双机配点中心放入列表里面，后续用来计算旋转矩阵
                pts_src.append(cent_allclass[m])
                pts_dst.append(cent_allclass2[n])
                matched_ids_cache.append(trac_id)
                break

    # 变换数据格式，用于后续计算变换矩阵
    pts_src = np.array(pts_src)
    pts_dst = np.array(pts_dst)
    matched_ids = matched_ids_cache.copy()
    return pts_src, pts_dst, matched_ids


def get_matched_ids(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2, corner_allclass, corner_allclass2,
                    A_max_id, B_max_id, coID_confirme):
    """Collect matched IDs and points for homography estimation.

    Notes (patched v2):
    - Fixes B_old_not_matched_ids indentation bug.
    - Makes flag_matched safe when track_bboxes2 is empty.
    - Allows coID_confirme to be a set or list.
    """
    matched_ids_cache = []
    A_new_ID = []
    B_new_ID = []
    A_pts = []
    B_pts = []
    A_pts_corner = []
    B_pts_corner = []
    A_old_not_matched_ids = []
    B_old_not_matched_ids = []
    A_old_not_matched_pts = []
    B_old_not_matched_pts = []
    A_old_not_matched_pts_corner = []
    B_old_not_matched_pts_corner = []

    pts_src = []
    pts_dst = []
    # Build quick lookup for B-side IDs (patched: avoid using stale persistent IDs)
    b_id2idx = {}
    for _n, _d in enumerate(track_bboxes2):
        try:
            b_id2idx[int(_d[0])] = _n
        except Exception:
            continue


    # A-side scan
    for m, dots in enumerate(track_bboxes):
        trac_id = int(dots[0])

        # Patched: persistent confirmed IDs are only valid if the ID exists in BOTH views in current frame.
        # Otherwise, using it would inject unpaired points and corrupt homography estimation / association.
        if coID_confirme is not None and trac_id in coID_confirme:
            n = b_id2idx.get(trac_id, None)
            if n is not None:
                matched_ids_cache.append(trac_id)
                pts_src.append(cent_allclass[m])
                pts_dst.append(cent_allclass2[n])
                continue
            # if not present in B this frame, fall through to normal logic

        # new id on A
        if trac_id > A_max_id:
            if trac_id not in A_new_ID:
                A_new_ID.append(trac_id)
                A_pts.append(cent_allclass[m])
                A_pts_corner.append([corner_allclass[2 * m], corner_allclass[2 * m + 1]])
            continue

        flag_matched = 0
        for n, dots2 in enumerate(track_bboxes2):
            trac2_id = int(dots2[0])

            # new id on B
            if trac2_id > B_max_id:
                if trac2_id not in B_new_ID:
                    B_new_ID.append(trac2_id)
                    B_pts.append(cent_allclass2[n])
                    B_pts_corner.append([corner_allclass2[2 * n], corner_allclass2[2 * n + 1]])
                continue

            if trac_id == trac2_id:
                matched_ids_cache.append(trac_id)
                pts_src.append(cent_allclass[m])
                pts_dst.append(cent_allclass2[n])
                flag_matched = 1
                break

        if flag_matched == 0 and trac_id not in A_old_not_matched_ids:
            A_old_not_matched_ids.append(trac_id)
            A_old_not_matched_pts.append(cent_allclass[m])
            A_old_not_matched_pts_corner.append([corner_allclass[2 * m], corner_allclass[2 * m + 1]])

    # B-side old unmatched
    for n, dots2 in enumerate(track_bboxes2):
        trac2_id = int(dots2[0])
        if trac2_id in matched_ids_cache:
            continue
        if trac2_id in B_new_ID:
            continue
        if trac2_id not in B_old_not_matched_ids:
            B_old_not_matched_ids.append(trac2_id)
            B_old_not_matched_pts.append(cent_allclass2[n])
            B_old_not_matched_pts_corner.append([corner_allclass2[2 * n], corner_allclass2[2 * n + 1]])

    pts_src = np.array(pts_src)
    pts_dst = np.array(pts_dst)
    matched_ids = matched_ids_cache.copy()

    # unpack corners
    A_pts_corner_flat = []
    for c in A_pts_corner:
        A_pts_corner_flat.extend(c)
    B_pts_corner_flat = []
    for c in B_pts_corner:
        B_pts_corner_flat.extend(c)
    A_old_corner_flat = []
    for c in A_old_not_matched_pts_corner:
        A_old_corner_flat.extend(c)
    B_old_corner_flat = []
    for c in B_old_not_matched_pts_corner:
        B_old_corner_flat.extend(c)

    return matched_ids, pts_src, pts_dst, A_new_ID, A_pts, A_pts_corner_flat, B_new_ID, B_pts, B_pts_corner_flat,            A_old_not_matched_ids, A_old_not_matched_pts, A_old_corner_flat,            B_old_not_matched_ids, B_old_not_matched_pts, B_old_corner_flat

def A_same_target_refresh_same_ID(A_new_ID_func, A_pts_func, A_pts_corner_func, f1_func, cent_allclass2_func,
                                  track_bboxes_func, track_bboxes2_func, matched_ids_func, det_bboxes, det_bboxes2,
                                  image2, coID_confirme, thres=100,
                                  iou_thr=0.10, center_thr=80.0):
    """Cross-view refresh for NEW IDs (A -> B), patched v2.

    Improvements:
    - Use projected bbox IoU + center gating instead of pure nearest-center (reduces mismatches).
    - Greedy one-to-one assignment to avoid many-to-one collisions.
    - Dynamic image size (no img_w/img_h hardcode).
    - coID_confirme can be set or list.
    """
    flag = 0
    if coID_confirme is None:
        coID_confirme = []
    IOU_flag = 0
    if len(A_pts_func) == 0 or track_bboxes2_func is None or len(track_bboxes2_func) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    if image2 is None or (not hasattr(image2, 'shape')):
        img_h, img_w = 10**9, 10**9
    else:
        img_h, img_w = image2.shape[:2]
    A_pts_func = np.array(A_pts_func).reshape(-1, 1, 2).astype(np.float32)
    A_pts_corner_func = np.array(A_pts_corner_func).reshape(-1, 1, 2).astype(np.float32)

    A_dst_func = cv2.perspectiveTransform(A_pts_func, f1_func)
    A_dst_corner_func = cv2.perspectiveTransform(A_pts_corner_func, f1_func)

    if A_dst_func is None or A_dst_corner_func is None:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    proj_bboxes, valid = _build_proj_bboxes(A_dst_corner_func, img_w, img_h)
    # target bboxes in B view
    b_bboxes = track_bboxes2_func[:, 1:5].astype(np.float32)

    candidates = []
    for ii in range(len(A_new_ID_func)):
        if not valid[ii]:
            continue
        pbox = proj_bboxes[ii]
        pcx, pcy = _bbox_center_xyxy(pbox)
        for jj in range(len(track_bboxes2_func)):
            bboxj = b_bboxes[jj]
            iou = _bbox_iou_xyxy(pbox, bboxj)
            if iou < iou_thr:
                # fallback to center gating
                bx, by = _bbox_center_xyxy(bboxj)
                dist = ((pcx - bx) ** 2 + (pcy - by) ** 2) ** 0.5
                if dist > center_thr:
                    continue
                score = max(0.0, 1.0 - dist / max(center_thr, 1e-6))  # [0,1]
            else:
                score = iou
            candidates.append((float(score), ii, jj))

    matches = _greedy_one2one(candidates, len(A_new_ID_func), len(track_bboxes2_func))
    if len(matches) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    for ii, jj, score in matches:
        # locate indices in A tracks by ID
        A_index = np.where(track_bboxes_func[:, 0] == A_new_ID_func[ii])[0]
        if len(A_index) == 0:
            continue
        A_index = int(A_index[0])
        B_index = int(jj)

        # avoid double-use of already matched IDs (keep consistent with old logic)
        if int(track_bboxes2_func[B_index, 0]) in matched_ids_func:
            continue

        min_id = int(min(int(track_bboxes2_func[B_index, 0]), int(A_new_ID_func[ii])))
        track_bboxes_func[A_index, 0] = min_id
        track_bboxes2_func[B_index, 0] = min_id
        _coid_add(coID_confirme, min_id)
        matched_ids_func.append(int(min_id))
        flag = 1

    return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

def B_same_target_refresh_same_ID(B_new_ID_func, B_pts_func, B_pts_corner_func, f2_func, cent_allclass_func,
                                  track_bboxes_func, track_bboxes2_func, matched_ids_func, det_bboxes, det_bboxes2,
                                  image1, coID_confirme, thres=100,
                                  iou_thr=0.10, center_thr=80.0):
    """Cross-view refresh for NEW IDs (B -> A), patched v2 (symmetric)."""
    flag = 0
    IOU_flag = 0
    if len(B_pts_func) == 0 or track_bboxes_func is None or len(track_bboxes_func) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    img_h, img_w = image1.shape[:2]
    B_pts_func = np.array(B_pts_func).reshape(-1, 1, 2).astype(np.float32)
    B_pts_corner_func = np.array(B_pts_corner_func).reshape(-1, 1, 2).astype(np.float32)

    B_dst_func = cv2.perspectiveTransform(B_pts_func, f2_func)
    B_dst_corner_func = cv2.perspectiveTransform(B_pts_corner_func, f2_func)

    if B_dst_func is None or B_dst_corner_func is None:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    proj_bboxes, valid = _build_proj_bboxes(B_dst_corner_func, img_w, img_h)
    a_bboxes = track_bboxes_func[:, 1:5].astype(np.float32)

    candidates = []
    for ii in range(len(B_new_ID_func)):
        if not valid[ii]:
            continue
        pbox = proj_bboxes[ii]
        pcx, pcy = _bbox_center_xyxy(pbox)
        for jj in range(len(track_bboxes_func)):
            bboxj = a_bboxes[jj]
            iou = _bbox_iou_xyxy(pbox, bboxj)
            if iou < iou_thr:
                bx, by = _bbox_center_xyxy(bboxj)
                dist = ((pcx - bx) ** 2 + (pcy - by) ** 2) ** 0.5
                if dist > center_thr:
                    continue
                score = max(0.0, 1.0 - dist / max(center_thr, 1e-6))
            else:
                score = iou
            candidates.append((float(score), ii, jj))

    matches = _greedy_one2one(candidates, len(B_new_ID_func), len(track_bboxes_func))
    if len(matches) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    for ii, jj, score in matches:
        B_index = np.where(track_bboxes2_func[:, 0] == B_new_ID_func[ii])[0]
        if len(B_index) == 0:
            continue
        B_index = int(B_index[0])
        A_index = int(jj)

        if int(track_bboxes_func[A_index, 0]) in matched_ids_func:
            continue

        min_id = int(min(int(track_bboxes_func[A_index, 0]), int(B_new_ID_func[ii])))
        track_bboxes_func[A_index, 0] = min_id
        track_bboxes2_func[B_index, 0] = min_id
        _coid_add(coID_confirme, min_id)
        matched_ids_func.append(int(min_id))
        flag = 1

    return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

def same_target_refresh_same_ID(
    A_old_not_matched_ids_func,
    A_old_not_matched_pts_func,
    A_old_not_matched_pts_corner_func,
    B_old_not_matched_ids_func=None,
    B_old_not_matched_pts_func=None,
    B_old_not_matched_pts_corner_func=None,
    f1_func=None,
    f2_func=None,
    track_bboxes_func=None,
    track_bboxes2_func=None,
    matched_ids_func=None,
    *,
    det_bboxes=None,
    det_bboxes2=None,
    image1=None,
    image2=None,
    coID_confirme=None,
    thres=100,
    iou_thr=0.10,
    center_thr=80.0,
):
    """Backward-compatible OLD-ID cross-view refresh (stitch), patched v2.2.

    This function is invoked by the main script to *align old IDs across views*.
    It must remain compatible with older call-sites that pass 11 positional args.

    Strategy:
      - Project A's unmatched boxes into view-B using f1.
      - Match projected boxes to B's current tracks (track_bboxes2) with IoU gating.
      - Enforce one-to-one assignment (greedy).
      - Optionally fall back to center-distance gating if IoU is too strict.
      - Unify B's track IDs to A's IDs.

    NOTE:
      - det_bboxes/det_bboxes2/image1/image2 are accepted for API compatibility.
      - If image2 size is unknown, boundary checks are skipped (geometry check only).
    """
    flag = 0
    if matched_ids_func is None:
        matched_ids_func = []
    if coID_confirme is None:
        coID_confirme = set()

    if track_bboxes_func is None:
        track_bboxes_func = []
    if track_bboxes2_func is None or len(track_bboxes2_func) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme
    if A_old_not_matched_ids_func is None or len(A_old_not_matched_ids_func) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme
    if f1_func is None:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    # Handle accidental argument shifting: if image2 is actually a set, treat it as coID_confirme.
    if isinstance(image2, set) and (coID_confirme is None or len(coID_confirme) == 0):
        coID_confirme = image2
        image2 = None

    # image2 size (optional)
    img2_h = img2_w = None
    if image2 is not None and hasattr(image2, "shape"):
        try:
            img2_h, img2_w = image2.shape[:2]
        except Exception:
            img2_h = img2_w = None

    import numpy as np
    import cv2

    # If corner points not provided, approximate from points (tiny boxes)
    if A_old_not_matched_pts_corner_func is None or len(A_old_not_matched_pts_corner_func) == 0:
        corners = []
        if A_old_not_matched_pts_func is not None and len(A_old_not_matched_pts_func) > 0:
            for (x, y) in A_old_not_matched_pts_func:
                corners.append([x - 1.0, y - 1.0])
                corners.append([x + 1.0, y + 1.0])
        else:
            return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme
        A_old_not_matched_pts_corner_func = corners

    A_corner = np.asarray(A_old_not_matched_pts_corner_func, dtype=np.float32).reshape(-1, 1, 2)
    try:
        A_dst_corner = cv2.perspectiveTransform(A_corner, np.asarray(f1_func, dtype=np.float64))
    except Exception:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    proj_bboxes, valid = _build_proj_bboxes(A_dst_corner, img2_w, img2_h)
    if proj_bboxes is None or len(proj_bboxes) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    A_ids = list(map(int, A_old_not_matched_ids_func))
    # valid-filtered projected boxes
    P = []
    A_ids_f = []
    for i, ok in enumerate(valid):
        if ok and i < len(A_ids):
            P.append(proj_bboxes[i])
            A_ids_f.append(A_ids[i])
    if len(P) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme
    P = np.asarray(P, dtype=np.float32)

    tb2 = np.asarray(track_bboxes2_func)
    if tb2.ndim != 2 or tb2.shape[1] < 5:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    B_ids_all = tb2[:, 0].astype(int).tolist()
    B_boxes_all = tb2[:, 1:5].astype(np.float32)

    # Exclude B ids that are already matched in matched_ids_func to reduce conflicts
    used_b = set()
    for pair in matched_ids_func:
        if isinstance(pair, (list, tuple)) and len(pair) >= 2:
            try:
                used_b.add(int(pair[1]))
            except Exception:
                pass

    keep_js = [j for j, bid in enumerate(B_ids_all) if bid not in used_b]
    if len(keep_js) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    B_ids = [B_ids_all[j] for j in keep_js]
    B_boxes = np.asarray([B_boxes_all[j] for j in keep_js], dtype=np.float32)

    # Build IoU candidates
    candidates = []
    for i in range(P.shape[0]):
        for jj in range(B_boxes.shape[0]):
            iou = float(_bbox_iou_xyxy(P[i], B_boxes[jj]))
            if iou >= float(iou_thr):
                candidates.append((iou, i, jj))

    matches = _greedy_one2one(candidates, P.shape[0], B_boxes.shape[0])

    # Center-distance fallback if IoU gives nothing
    if len(matches) == 0 and center_thr is not None:
        cthr = float(center_thr)
        cand2 = []
        for i in range(P.shape[0]):
            cx1, cy1 = _bbox_center_xyxy(P[i])
            for jj in range(B_boxes.shape[0]):
                cx2, cy2 = _bbox_center_xyxy(B_boxes[jj])
                d = float(((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2) ** 0.5)
                if d <= cthr:
                    # use negative distance as score so "higher is better"
                    cand2.append((-d, i, jj))
        matches = _greedy_one2one(cand2, P.shape[0], B_boxes.shape[0])

    if len(matches) == 0:
        return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme

    # Commit: unify B_id -> A_id
    for i, jj, score in matches:
        a_id = int(A_ids_f[i])
        b_id = int(B_ids[jj])

        # update all rows in tb2 with this B id
        mask = (tb2[:, 0].astype(int) == b_id)
        tb2[mask, 0] = a_id

        matched_ids_func.append([a_id, b_id])
        _coid_add(coID_confirme, a_id)
        # patched: do NOT persist old B-id (it is replaced by a_id and becomes stale)
        flag = 1

    # Keep numpy array to avoid list/np slicing bugs in main()
    track_bboxes2_func = tb2
    return track_bboxes_func, track_bboxes2_func, matched_ids_func, flag, coID_confirme