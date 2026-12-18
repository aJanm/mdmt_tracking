# _*_ coding: utf-8 _*_
# @Time    :2022/7/12 16:38
# @Author  :LiuZhihao
# @File    :supplement.py

# Copyright (c) OpenMMLab. All rights reserved.
import os
import os.path as osp
import tempfile
from argparse import ArgumentParser

import mmcv

from mmtrack.apis import inference_mot, init_model
import cv2
import xml.etree.ElementTree as ET
import torch
import numpy as np
import json
import time
# 改成v2版本的patch
from utils.matching_pure_patched_v2_20260121 import matching, calculate_cent_corner_pst
from utils.common_patched_v2_20260121_persistfix import read_xml_r, all_nms, get_matched_ids_frame1, get_matched_ids, A_same_target_refresh_same_ID, B_same_target_refresh_same_ID, same_target_refresh_same_ID
from runtimegeom_utils.trans_matrix_runtime_diag import supp_compute_transf_matrix as compute_transf_matrix
from utils.supplement_patched_v2_20260121 import not_matched_supplement, low_confidence_target_refresh_same_ID

# ===================== FAST PATCH (v3): optional matching-visualization + quieter logs =====================
def _maybe_save_matching_fusion(left_img, right_img, H, out_path, frame_i, args):
    """Save cross-view fusion visualization (expensive). Disabled by default for speed."""
    if args is None:
        return
    if getattr(args, "skip_vis", False):
        return
    if not getattr(args, "save_matching_vis", False):
        return
    stride = int(getattr(args, "matching_vis_stride", 50))
    if stride > 1 and (frame_i % stride != 0):
        return
    try:
        import os
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        import cv2
        import numpy as np
        # Keep original canvas behavior: (w1+w2, h1+h2)
        Hmat = np.asarray(H, dtype=np.float64)
        canvas = cv2.warpPerspective(left_img, Hmat, (left_img.shape[1] + right_img.shape[1],
                                                     left_img.shape[0] + right_img.shape[0]))
        fused = canvas.astype(np.float32) * 0.5
        fused[0:right_img.shape[0], 0:right_img.shape[1]] += right_img.astype(np.float32) * 0.5
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        cv2.imwrite(out_path, fused, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    except Exception as e:
        if getattr(args, "verbose", False):
            print("[warn] matching fusion save failed:", repr(e))


def _bbox_iou_xyxy(box1, box2):
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area1 = max(0.0, float(box1[2] - box1[0])) * max(0.0, float(box1[3] - box1[1]))
    area2 = max(0.0, float(box2[2] - box2[0])) * max(0.0, float(box2[3] - box2[1]))
    denom = area1 + area2 - inter
    return inter / denom if denom > 0 else 0.0


def _project_points(H, pts):
    if H is None or pts is None or len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(pts, np.asarray(H, dtype=np.float64))
    return proj.reshape(-1, 2)


def _log_runtime_geometry(args, sequence, frame_i, direction, H, pts_src, pts_dst, matched_ids,
                          src_img, dst_img, state):
    """Append the exact runtime transform and fit diagnostics for post-hoc evaluation."""
    log_dir = getattr(args, 'runtime_geometry_log', None)
    if not log_dir:
        return
    os.makedirs(log_dir, exist_ok=True)
    path = os.path.join(log_dir, sequence + '.jsonl')
    record = {
        'sequence': sequence,
        'frame': int(frame_i),
        'direction': direction,
        'H': np.asarray(H, dtype=np.float64).tolist(),
        'src_shape_hw': [int(src_img.shape[0]), int(src_img.shape[1])],
        'dst_shape_hw': [int(dst_img.shape[0]), int(dst_img.shape[1])],
        'fit_src_points': np.asarray(pts_src, dtype=np.float64).reshape(-1, 2).tolist(),
        'fit_dst_points': np.asarray(pts_dst, dtype=np.float64).reshape(-1, 2).tolist(),
        'fit_track_ids': [int(v) for v in matched_ids],
        'estimator': state or {},
    }
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')


def _project_boxes(H, boxes_xyxy):
    if H is None or boxes_xyxy is None or len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    corners = []
    for b in boxes_xyxy:
        x1, y1, x2, y2 = [float(v) for v in b]
        corners.append([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
    corners = np.asarray(corners, dtype=np.float32).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, np.asarray(H, dtype=np.float64)).reshape(-1, 4, 2)
    x_min = proj[:, :, 0].min(axis=1)
    y_min = proj[:, :, 1].min(axis=1)
    x_max = proj[:, :, 0].max(axis=1)
    y_max = proj[:, :, 1].max(axis=1)
    return np.stack([x_min, y_min, x_max, y_max], axis=1)


def _candidate_conflict_stats(src_tracks, dst_tracks, H, dst_centers, iou_thr, center_thr):
    if H is None or len(src_tracks) == 0 or len(dst_tracks) == 0:
        return 0, 0, len(src_tracks), len(dst_tracks), 0
    src_boxes = np.asarray(src_tracks[:, 1:5], dtype=np.float32)
    dst_boxes = np.asarray(dst_tracks[:, 1:5], dtype=np.float32)
    src_centers = np.stack([(src_boxes[:, 0] + src_boxes[:, 2]) * 0.5,
                            (src_boxes[:, 1] + src_boxes[:, 3]) * 0.5], axis=1)
    proj_centers = _project_points(H, src_centers)
    proj_boxes = _project_boxes(H, src_boxes)
    dst_centers = np.asarray(dst_centers, dtype=np.float32)

    src_conflicted = 0
    edges = 0
    dst_hit = np.zeros((len(dst_tracks),), dtype=np.int32)
    for i in range(len(src_tracks)):
        cand = 0
        for j in range(len(dst_tracks)):
            iou = _bbox_iou_xyxy(proj_boxes[i], dst_boxes[j])
            center_dist = float(np.linalg.norm(proj_centers[i] - dst_centers[j]))
            if iou >= iou_thr or center_dist <= center_thr:
                cand += 1
                dst_hit[j] += 1
        if cand > 1:
            src_conflicted += 1
        edges += cand
    dst_conflicted = int(np.sum(dst_hit > 1))
    return src_conflicted, dst_conflicted, len(src_tracks), len(dst_tracks), edges


def _count_id_overrides(before_tracks, after_tracks, iou_thr=0.98):
    if len(before_tracks) == 0 or len(after_tracks) == 0:
        return 0
    before_boxes = np.asarray(before_tracks[:, 1:5], dtype=np.float32)
    after_boxes = np.asarray(after_tracks[:, 1:5], dtype=np.float32)
    used = set()
    override = 0
    for i in range(len(before_tracks)):
        best_j = -1
        best_iou = -1.0
        for j in range(len(after_tracks)):
            if j in used:
                continue
            iou = _bbox_iou_xyxy(before_boxes[i], after_boxes[j])
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_thr:
            used.add(best_j)
            if int(before_tracks[i, 0]) != int(after_tracks[best_j, 0]):
                override += 1
    return override





def main():
    # root = "F:/Multi-Drone_Collaborative_Object_Detection/2025_05_MMDet_MMTrack_MDMT"
    root = "/data01/zoujian/MDMT/2025_11_MMDet_MMTrack_MDMT" # 2025年11月23日
    parser = ArgumentParser()
    # parser.add_argument('--config', default='./configs/mot/bytetrack/bytetrack_autoassign_full_mdmt-private-half.py',
    #                     help='config file')
    parser.add_argument('--config1',
                        default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/configs/mot/bytetrack/COCO_1.py',
                        help='config file')
    parser.add_argument('--config2',
                        default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/configs/mot/bytetrack/COCO_2.py',
                        help='config file')

    # parser.add_argument('--input', default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/dataset/MDMT_dataset/test/1/',
    #                     help='input video file or folder')

    parser.add_argument('--input', default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/dataset/MDMT_dataset/test/1/',
                        help='input video file or folder') # 2025年11月23日
     
    parser.add_argument('--xml_dir', default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/dataset/MDMT_dataset/new_xml/',
                        help='input xml file of the groundtruth')

    parser.add_argument('--result_dir',
                        default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/dataset/MDMT_dataset/json_resultfiles2/',
                        help='result_dir name, no "/" in the end')
    parser.add_argument('--method', default='NMS-one_carafe_bytetrack_full_mdmt', help='the output directory name used in result_dir')

    parser.add_argument(
        '--output', default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/dataset/MDMT_dataset/1.mp4', help='output video file (mp4 format) or folder')
    parser.add_argument(
        '--output2', default=root+'/Multi-Drone-Multi-Object-Detection-and-Tracking-main/dataset/MDMT_dataset/2.mp4', help='output video file (mp4 format) or folder')
    # parser.add_argument('--checkpoint1',
    #                     default=root+"/mmdetection-2.22.0/wordir/COCO_1/COCO_1.pth",
    #                     help='checkpoint file, can be initialized in config files')
    # parser.add_argument('--checkpoint2',
    #                     default=root+"/mmdetection-2.22.0/wordir/COCO_2/COCO_2.pth",
    #                     help='checkpoint file, can be initialized in config files')
    # 2025年11月24日
    # parser.add_argument('--checkpoint1',
    #                     default=root+"/mmdetection-2.22.0/wordir/COCO_1/epoch_3.pth",
    #                     help='checkpoint file, can be initialized in config files')
    # parser.add_argument('--checkpoint2',
    #                     default=root+"/mmdetection-2.22.0/wordir/COCO_2/epoch_3.pth",
    #                     help='checkpoint file, can be initialized in config files')

    # 2025年12月7日 2026年1月28日  2026年2月2日再试试
    parser.add_argument('--checkpoint1',
                        default=root+"/mmdetection-2.22.0/wordir/COCO_1/epoch_9.pth",
                        help='checkpoint file, can be initialized in config files')
    parser.add_argument('--checkpoint2',
                        default=root+"/mmdetection-2.22.0/wordir/COCO_2/epoch_6.pth",
                        help='checkpoint file, can be initialized in config files')
    
    # 2026年1月28日试试latest.pth   2026年2月2日注释
    # parser.add_argument('--checkpoint1',
    #                     default=root+"/mmdetection-2.22.0/wordir/COCO_1/latest.pth",
    #                     help='checkpoint file, can be initialized in config files')
    # parser.add_argument('--checkpoint2',
    #                     default=root+"/mmdetection-2.22.0/wordir/COCO_2/latest.pth",
    #                     help='checkpoint file, can be initialized in config files')

    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.0,
        help='The threshold of score to filter bboxes.')
    parser.add_argument(
        '--device', default='cuda:5', help='device used for inference')
    parser.add_argument(
        '--show',
        # default=True,
        action='store_true',
        help='whether show the results on the fly')
    parser.add_argument(
        '--backend',
        choices=['cv2', 'plt'],
        default='cv2',
        help='the backend to visualize the results')
    parser.add_argument('--fps', default=10, help='FPS of the output video')
    parser.add_argument('--skip_vis', action='store_true', help='skip per-frame visualization and video writing for speed')
    parser.add_argument('--save_matching_vis', action='store_true',
                        help='(slow) save matching fusion jpgs under --matching_vis_dir')
    parser.add_argument('--matching_vis_stride', type=int, default=50,
                        help='save matching fusion every N frames (default: 50)')
    parser.add_argument('--matching_vis_dir', default='./matchingimages',
                        help='directory to save matching fusion visualizations')
    parser.add_argument('--verbose', action='store_true',
                        help='enable verbose debug prints (otherwise silence some module prints)')
    # print("2025年11月23日")
    print("2026年1月20日")
    parser.add_argument(
        '--homography-min-points',
        type=int,
        default=5,
        help='Minimum matched points required to estimate homography.')
    parser.add_argument(
        '--homography-ransac-thresh',
        type=float,
        default=5.0,
        help='RANSAC reprojection threshold for homography estimation.')
    parser.add_argument(
        '--homography-ema-alpha',
        type=float,
        default=1.0,
        help='EMA smoothing factor for homography update (1.0 disables smoothing).')

    parser.add_argument(
        '--homography-stride',
        type=int,
        default=1,
        help='Recompute homography every N frames; reuse last H for intermediate frames (speed vs. accuracy).')
    parser.add_argument('--runtime-geometry-log', default=None,
                        help='Optional directory for per-frame runtime homographies (JSONL, diagnostic only).')
    # ===== Patched v2 cross-view association knobs =====
    parser.add_argument('--xview-iou-thr', type=float, default=0.10, help='IoU threshold for cross-view one-to-one matching')
    parser.add_argument('--xview-center-thr', type=float, default=80.0, help='center-distance threshold (pixels) as fallback gating')
    parser.add_argument('--persist-coid', action='store_true', help='keep confirmed coIDs across frames (recommended)')
    parser.add_argument('--xview-enable-oldid', action='store_true', default=False,
                    help='Enable old-ID stitching across views (riskier; may hurt IDF1).')

    # ===== Additional tuning knobs (Feb 2026) =====
    parser.add_argument('--xview-match-thres', type=float, default=80.0,
                        help='Score/quality threshold used inside A/B_same_target_refresh_same_ID (default 80)')
    parser.add_argument('--xview-oldid-thres', type=float, default=100.0,
                        help='Threshold for same_target_refresh_same_ID when --xview-enable-oldid is set (default 100)')
    parser.add_argument('--supplement-thres', type=float, default=50.0,
                        help='Threshold for not_matched_supplement (default 50)')
    parser.add_argument('--nms-thr', type=float, default=0.3,
                        help='NMS IoU threshold for all_nms (default 0.3)')
    parser.add_argument('--nms-before-match', action='store_true',
                        help='Apply NMS to track_bboxes BEFORE cross-view matching (can improve IDF1 if duplicates exist)')
    parser.add_argument('--enable-lowconf-refresh', action='store_true',
                        help='Enable low_confidence_target_refresh_same_ID to recover missed tracks (may help MOTA, can hurt IDF1 if too aggressive)')
    parser.add_argument('--disable-pmcp', action='store_true',
                        help='Disable PMCP ablation: skip pre-match candidate purification before cross-view matching.')
    parser.add_argument('--disable-tsg', action='store_true',
                        help='Disable TSG ablation: remove temporal stabilization and use instantaneous homography updates.')
    parser.add_argument('--disable-cip', action='store_true',
                        help='Disable CIP ablation: skip conservative identity persistence and recovery stages.')


    args = parser.parse_args()
    ablation_flags = []
    if args.disable_pmcp:
        ablation_flags.append('w/o-PMCP')
    if args.disable_tsg:
        ablation_flags.append('w/o-TSG')
    if args.disable_cip:
        ablation_flags.append('w/o-CIP')
    if not ablation_flags:
        ablation_flags.append('full')
    diag_stats = dict(
        seq_count=0,
        frame_count=0,
        pmcp_frames=0,
        pmcp_boxes_before=0,
        pmcp_boxes_after=0,
        pmcp_removed=0,
        pmcp_edges_before=0,
        pmcp_edges_after=0,
        pmcp_src_conflicts_before=0,
        pmcp_src_conflicts_after=0,
        pmcp_dst_conflicts_before=0,
        pmcp_dst_conflicts_after=0,
        tsg_forward_updates=0,
        tsg_backward_updates=0,
        tsg_forward_reuse=0,
        tsg_backward_reuse=0,
        tsg_forward_corr=0,
        tsg_backward_corr=0,
        tsg_residual_count=0,
        tsg_residual_sum=0.0,
        tsg_residual_sumsq=0.0,
        tsg_jitter_count=0,
        tsg_jitter_sum=0.0,
        tsg_jitter_sumsq=0.0,
        cip_pairs_before=0,
        cip_pairs_after_ab=0,
        cip_pairs_after_oldid=0,
        cip_pairs_after_supp=0,
        cip_oldid_calls=0,
        cip_supp_calls=0,
        cip_lowconf_calls=0,
        cip_override_ab=0,
        cip_override_oldid=0,
        cip_override_supp=0,
    )
    # ---- Fast patch v3: make inference deterministic and faster ----
    torch.set_grad_enabled(False)
    try:
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass

    # Silence extremely frequent prints from the supplement module unless --verbose is set.
    if not getattr(args, "verbose", False):
        try:
            import importlib
            _supp_mod = importlib.import_module("utils.supplement_patched_v2_20260121")
            _supp_mod.print = lambda *a, **k: None
        except Exception:
            pass


    assert args.output or args.show
    loopp = 0
    # load images
    track_bboxes_old = []
    track_bboxes2_old = []
    time_start_all = time.time()
    for dirrr in sorted(os.listdir(args.input)):
        if "-2" in dirrr:
            print("dirrr has -2")
            continue
        if "-1" not in dirrr and "-2" not in dirrr:
            continue
        diag_stats['seq_count'] += 1
        # loopp += 1
        # if loopp < 4:
        #     continue
        # print(os.path.join(args.input+dirrr+"/"))
        sequence_dir = os.path.join(args.input + dirrr + "/")
        if osp.isdir(sequence_dir):
            imgs = sorted(
                filter(lambda x: x.endswith(('.jpg', '.png', '.jpeg')),
                       # os.listdir(args.input)),
                       os.listdir(sequence_dir)),
                key=lambda x: int(x.split('.')[0]))
            IN_VIDEO = False
        else:
            # imgs = mmcv.VideoReader(args.input)
            imgs = mmcv.VideoReader(sequence_dir)
            IN_VIDEO = True
        # define output
        if args.output is not None:
            if args.output.endswith('.mp4'):
                OUT_VIDEO = True
                out_dir = tempfile.TemporaryDirectory()
                out_path = out_dir.name
                _out = args.output.rsplit(os.sep, 1)
                if len(_out) > 1:
                    os.makedirs(_out[0], exist_ok=True)
            else:
                OUT_VIDEO = False
                out_path = args.output
                os.makedirs(out_path, exist_ok=True)
        if args.output2 is not None:
            if args.output2.endswith('.mp4'):
                OUT_VIDEO = True
                out_dir2 = tempfile.TemporaryDirectory()
                out_path2 = out_dir2.name
                _out2 = args.output2.rsplit(os.sep, 1)
                if len(_out2) > 1:
                    os.makedirs(_out2[0], exist_ok=True)
            else:
                OUT_VIDEO = False
                out_path2 = args.output2
                os.makedirs(out_path2, exist_ok=True)
    
        fps = args.fps
        if args.show or OUT_VIDEO:
            if fps is None and IN_VIDEO:
                fps = imgs.fps
            if not fps:
                raise ValueError('Please set the FPS for the output video.')
            fps = int(fps)

        # build the model from a config file and a checkpoint file
        # print(args.checkpoint)
        model = init_model(args.config1, args.checkpoint1, device=args.device)
        model2 = init_model(args.config2, args.checkpoint2, device=args.device)

        prog_bar = mmcv.ProgressBar(len(imgs))

        matched_ids = []
        A_max_id = 0
        B_max_id = 0

        result_dict = {}
        result_dict2 = {}
        supplement_dict = {}
        supplement_dict2 = {}
        time_start = time.time()
        # patched v2: persistent cross-view confirmed IDs across frames
        coID_confirme_global = set() if args.persist_coid else None
        prev_proj_centers_a2b = {}
        # test and show/save the images
        for i, img in enumerate(imgs):
            diag_stats['frame_count'] += 1
            flag = 0
            coID_confirme = coID_confirme_global if coID_confirme_global is not None else []
            supplement_bbox = np.array([])
            supplement_bbox2 = np.array([])
            if isinstance(img, str):
                # img = osp.join(args.input, img)
                img = osp.join(sequence_dir, img)
                img2 = img.replace("/1/", "/2/")
                img2 = img2.replace("-1", "-2")
                # print(img2)
                image1 = cv2.imread(img)
                image2 = cv2.imread(img2)

            # for the first frame----offline
            if i == 0:
                # 解析第一帧对应的XML标签（读取标注框和ID）
                sequence1 = img.split("/")[-2]
                xml_file1 = os.path.join(args.xml_dir, "1", sequence1 + ".xml")
                sequence2 = img2.split("/")[-2]
                xml_file2 = os.path.join(args.xml_dir, "2", sequence2 + ".xml")

                # print(xml_file2)
                bboxes1, ids1, labels1 = read_xml_r(xml_file1, i)
                bboxes2, ids2, labels2 = read_xml_r(xml_file2, i)
                # print(bboxes1)


                # 第一帧做完之后不进行后续操作，后续操作从第二帧开始
                # continue

            # inference process
            max_id = max(A_max_id, B_max_id)
            result, max_id = inference_mot(model, img, frame_id=i, bboxes1=bboxes1, ids1=ids1, labels1=labels1,
                                           max_id=max_id)
            # result = dict(det_bboxes=det_results['bbox_results'],
            #             track_bboxes=track_results['bbox_results'])
            det_bboxes = result['det_bboxes'][0]
            track_bboxes = result['track_bboxes'][0]
            result2, max_id = inference_mot(model2, img2, frame_id=i, bboxes1=bboxes2, ids1=ids2, labels1=labels2,
                                            max_id=max_id)
            det_bboxes2 = result2['det_bboxes'][0]
            track_bboxes2 = result2['track_bboxes'][0]
            track_bboxes_raw = track_bboxes.copy()
            track_bboxes2_raw = track_bboxes2.copy()

            # (optional) NMS before cross-view matching to reduce duplicate tracks that can confuse ID refresh.
            if args.nms_before_match and not args.disable_pmcp:
                pmcp_before = len(track_bboxes) + len(track_bboxes2)
                track_bboxes = all_nms(track_bboxes, args.nms_thr)
                track_bboxes2 = all_nms(track_bboxes2, args.nms_thr)
                result['track_bboxes'][0] = track_bboxes
                result2['track_bboxes'][0] = track_bboxes2
                pmcp_after = len(track_bboxes) + len(track_bboxes2)
                diag_stats['pmcp_frames'] += 1
                diag_stats['pmcp_boxes_before'] += pmcp_before
                diag_stats['pmcp_boxes_after'] += pmcp_after
                diag_stats['pmcp_removed'] += max(pmcp_before - pmcp_after, 0)

            result_dict["frame={}".format(i)] = track_bboxes[:, 0:5].tolist()
            result_dict2["frame={}".format(i)] = track_bboxes2[:, 0:5].tolist()
            # '''
            # 计算追踪目标中心点，进而计算两机间变换矩阵
            cent_allclass, corner_allclass = calculate_cent_corner_pst(image1,
                                                                       track_bboxes)  # corner_allclass:ndarray 2n*2
            cent_allclass2, corner_allclass2 = calculate_cent_corner_pst(image2,
                                                                         track_bboxes2)  # cent_allclass:ndarray n*2

            # 第一帧：
            if i == 0:
                # 遍历两个track_bboxes，计算匹配点和matchedID
                pts_src, pts_dst, matched_ids = get_matched_ids_frame1(track_bboxes, track_bboxes2, cent_allclass,
                                                                       cent_allclass2)
                A_max_id = max(A_max_id, max(track_bboxes[:, 0]))
                B_max_id = max(B_max_id, max(track_bboxes2[:, 0]))
                # 计算变换矩阵f
                if len(pts_src) >= 5:
                    f1, status1 = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC, 5.0)
                    f2, status2 = cv2.findHomography(pts_dst, pts_src, cv2.RANSAC, 5.0)
                    # print(f1, f2)
                    f1_last = f1
                    f2_last = f2
                    _log_runtime_geometry(args, sequence1, i, 'A2B', f1, pts_src, pts_dst, matched_ids,
                        image1, image2, {'source': 'bootstrap_ransac', 'n_points': int(len(pts_src)),
                        'inliers': int(np.asarray(status1).sum()) if status1 is not None else None,
                        'inlier_ratio': float(np.asarray(status1).mean()) if status1 is not None else None,
                        'updated': True})
                    _log_runtime_geometry(args, sequence1, i, 'B2A', f2, pts_dst, pts_src, matched_ids,
                        image2, image1, {'source': 'bootstrap_ransac', 'n_points': int(len(pts_dst)),
                        'inliers': int(np.asarray(status2).sum()) if status2 is not None else None,
                        'inlier_ratio': float(np.asarray(status2).mean()) if status2 is not None else None,
                        'updated': True})
                    # 图像融合可视化
                    '''
                    leftImage = image1
                    rightImage = image2
                    resulttt = cv2.warpPerspective(leftImage, f1, (leftImage.shape[1] + rightImage.shape[1], leftImage.shape[0] + rightImage.shape[0]))
                    # 融合方法1
                    resulttt.astype(np.float32)
                    resulttt = resulttt / 2
                    resulttt[0:rightImage.shape[0], 0:rightImage.shape[1]] += rightImage / 2
                    cv2.imwrite("./matchingimages/matching{}.jpg".format(i), resulttt)
                    '''
                # sift 全局匹配（试验）
                # matching(image1, image2, cent_allclass, corner_allclass, 1)
                # '''
                if args.output is not None:
                    if IN_VIDEO or OUT_VIDEO:
                        out_file = osp.join(out_path, f'{i:06d}.jpg')
                        out_file2 = osp.join(out_path2, f'{i:06d}.jpg')
                    else:
                        out_file = osp.join(out_path, img.rsplit(os.sep, 1)[-1])
                        out_file2 = osp.join(out_path2, img.rsplit(os.sep, 1)[-1])
                else:
                    out_file = None
                if not args.skip_vis:
                    model.show_result(
                        img,
                        result,
                        score_thr=args.score_thr,
                        show=args.show,
                        wait_time=int(1000. / fps) if fps else 0,
                        out_file=out_file,
                        backend=args.backend)
                    model2.show_result(
                        img2,
                        result2,
                        score_thr=args.score_thr,
                        show=args.show,
                        wait_time=int(1000. / fps) if fps else 0,
                        out_file=out_file2,
                        backend=args.backend)
                # '''
                prog_bar.update()
                continue
            ###########################################################################################################################
            # 第一帧结束，后续帧通过MOT模型进行跟踪，对新产生的ID通过旋转矩阵进行双机匹配（旋转矩阵通过上一帧已匹配目标计算）
            # matched_ids
            # 遍历两个track_bboxes，计算匹配点和matchedID,并得到新增ID及其中心点

            matched_ids, pts_src, pts_dst, A_new_ID, A_pts, A_pts_corner, B_new_ID, B_pts, B_pts_corner, \
            A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner, B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner \
                = get_matched_ids(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2, corner_allclass,
                                  corner_allclass2, A_max_id, B_max_id, coID_confirme)
            # print(track_bboxes[:, 0])
            # print(sorted(matched_ids))
            # if len(track_bboxes) != 0:
            #     A_max_id = max(A_max_id, max(track_bboxes[:, 0]))
            #     B_max_id = max(B_max_id, max(track_bboxes2[:, 0]))

            # 计算变换矩阵f
            # print(len(pts_src))
            diag_stats['tsg_forward_corr'] += len(pts_src)
            if (not args.disable_tsg) and args.homography_stride > 1 and (i % args.homography_stride) != 0:
                f1 = f1_last
                diag_stats['tsg_forward_reuse'] += 1
                fwd_state = {'source': 'stride_reuse', 'n_points': int(len(pts_src)),
                             'inliers': None, 'inlier_ratio': None}
            else:
                diag_stats['tsg_forward_updates'] += 1
                f1, f1_last = compute_transf_matrix(
                pts_src,
                pts_dst,
                f1_last,
                image1,
                image2,
                min_points=args.homography_min_points,
                ransac_thresh=args.homography_ransac_thresh,
                ema_alpha=(1.0 if args.disable_tsg else args.homography_ema_alpha),
            )
                fwd_state = getattr(compute_transf_matrix, 'last_diag', {})
            _log_runtime_geometry(args, sequence1, i, 'A2B', f1, pts_src, pts_dst, matched_ids,
                                  image1, image2, fwd_state)
            # '''
            # 图像融合可视化
            # (fast patch v3) optional fusion visualization (disabled by default; enable with --save_matching_vis)
            _maybe_save_matching_fusion(image1, image2, f1,
                                    f"{args.matching_vis_dir}/matching{i}-1.jpg", i, args)
            # '''
            # 进行ID更改，将能匹配的新目标赋予同ID(选取旧ID作为关联ID) 正向匹配（A→B）
            diag_stats['cip_pairs_before'] += len(matched_ids)
            pre_ab_track_bboxes = track_bboxes.copy()
            pre_ab_track_bboxes2 = track_bboxes2.copy()
            if not args.disable_cip:
                track_bboxes, track_bboxes2, matched_ids, flag, coID_confirme = \
                    A_same_target_refresh_same_ID(A_new_ID, A_pts, A_pts_corner, f1, cent_allclass2, track_bboxes,
                                                  track_bboxes2, matched_ids, det_bboxes, det_bboxes2, image2,
                                                  coID_confirme, thres=args.xview_match_thres, iou_thr=args.xview_iou_thr, center_thr=args.xview_center_thr)
                if flag == 1:
                    if getattr(args, "verbose", False):
                        print("flag == 1")
                    flag = 0
            # 更新result
            result['track_bboxes'][0] = track_bboxes
            result2['track_bboxes'][0] = track_bboxes2
            ####################################################222###################################################
            matched_ids, pts_src, pts_dst, A_new_ID, A_pts, A_pts_corner, B_new_ID, B_pts, B_pts_corner, \
            A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner, B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner \
                = get_matched_ids(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2, corner_allclass,
                                  corner_allclass2, A_max_id, B_max_id, coID_confirme)
            diag_stats['tsg_backward_corr'] += len(pts_dst)
            if (not args.disable_tsg) and args.homography_stride > 1 and (i % args.homography_stride) != 0:
                f2 = f2_last
                diag_stats['tsg_backward_reuse'] += 1
                bwd_state = {'source': 'stride_reuse', 'n_points': int(len(pts_dst)),
                             'inliers': None, 'inlier_ratio': None}
            else:
                diag_stats['tsg_backward_updates'] += 1
                f2, f2_last = compute_transf_matrix(
                pts_dst,
                pts_src,
                f2_last,
                image2,
                image1,
                min_points=args.homography_min_points,
                ransac_thresh=args.homography_ransac_thresh,
                ema_alpha=(1.0 if args.disable_tsg else args.homography_ema_alpha),
            )
                bwd_state = getattr(compute_transf_matrix, 'last_diag', {})
            _log_runtime_geometry(args, sequence1, i, 'B2A', f2, pts_dst, pts_src, matched_ids,
                                  image2, image1, bwd_state)
            # 图像融合可视化
            # (fast patch v3) optional fusion visualization (disabled by default; enable with --save_matching_vis)
            _maybe_save_matching_fusion(image2, image1, f2,
                                    f"{args.matching_vis_dir}/matching{i}-2.jpg", i, args)
            if args.nms_before_match:
                raw_centers2 = np.stack([
                    (track_bboxes2_raw[:, 1] + track_bboxes2_raw[:, 3]) * 0.5,
                    (track_bboxes2_raw[:, 2] + track_bboxes2_raw[:, 4]) * 0.5
                ], axis=1) if len(track_bboxes2_raw) != 0 else np.zeros((0, 2), dtype=np.float32)
                raw_centers1 = np.stack([
                    (track_bboxes_raw[:, 1] + track_bboxes_raw[:, 3]) * 0.5,
                    (track_bboxes_raw[:, 2] + track_bboxes_raw[:, 4]) * 0.5
                ], axis=1) if len(track_bboxes_raw) != 0 else np.zeros((0, 2), dtype=np.float32)
                src_conf_b, dst_conf_b, _, _, edges_b = _candidate_conflict_stats(
                    track_bboxes_raw, track_bboxes2_raw, f1, raw_centers2, args.xview_iou_thr, args.xview_center_thr)
                src_conf_a, dst_conf_a, _, _, edges_a = _candidate_conflict_stats(
                    track_bboxes, track_bboxes2, f1, cent_allclass2, args.xview_iou_thr, args.xview_center_thr)
                src_conf_b2, dst_conf_b2, _, _, edges_b2 = _candidate_conflict_stats(
                    track_bboxes2_raw, track_bboxes_raw, f2, raw_centers1, args.xview_iou_thr, args.xview_center_thr)
                src_conf_a2, dst_conf_a2, _, _, edges_a2 = _candidate_conflict_stats(
                    track_bboxes2, track_bboxes, f2, cent_allclass, args.xview_iou_thr, args.xview_center_thr)
                diag_stats['pmcp_edges_before'] += edges_b + edges_b2
                diag_stats['pmcp_edges_after'] += edges_a + edges_a2
                diag_stats['pmcp_src_conflicts_before'] += src_conf_b + src_conf_b2
                diag_stats['pmcp_src_conflicts_after'] += src_conf_a + src_conf_a2
                diag_stats['pmcp_dst_conflicts_before'] += dst_conf_b + dst_conf_b2
                diag_stats['pmcp_dst_conflicts_after'] += dst_conf_a + dst_conf_a2
            # 进行ID更改，将能匹配的新目标赋予同ID(选取旧ID作为关联ID) 反向匹配（B→A）  
            if not args.disable_cip:
                track_bboxes, track_bboxes2, matched_ids, flag, coID_confirme = \
                    B_same_target_refresh_same_ID(B_new_ID, B_pts, B_pts_corner, f2, cent_allclass, track_bboxes,
                                                  track_bboxes2, matched_ids, det_bboxes, det_bboxes2, image1,
                                                  coID_confirme, thres=args.xview_match_thres, iou_thr=args.xview_iou_thr, center_thr=args.xview_center_thr)
                diag_stats['cip_override_ab'] += _count_id_overrides(pre_ab_track_bboxes, track_bboxes)
                diag_stats['cip_override_ab'] += _count_id_overrides(pre_ab_track_bboxes2, track_bboxes2)
            diag_stats['cip_pairs_after_ab'] += len(matched_ids)
            ##################3##################3##################3##################3
            # 不是新目标，且没有匹配上的旧目标，在此处再计算一下看有没有能对的上的ID，防止在新目标出现时没对上那么后续就再也对不上的情况（对比试验/消融实验？？？？）
            matched_ids, pts_src, pts_dst, A_new_ID, A_pts, A_pts_corner, B_new_ID, B_pts, B_pts_corner, \
                A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner, B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner \
                = get_matched_ids(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2, corner_allclass,
                                  corner_allclass2, A_max_id, B_max_id, coID_confirme)
            # # 不是新目标，且没有匹配上的旧目标，在此处再计算一下看有没有能对的上的ID，防止在新目标出现时没对上那么后续就再也对不上的情况（对比试验/消融实验？？？？）
            # track_bboxes, track_bboxes2, matched_ids, flag, coID_confirme = same_target_refresh_same_ID(A_old_not_matched_ids,
            #                                                                              A_old_not_matched_pts,
            #                                                                              A_old_not_matched_pts_corner,
            #                                                                              f1,
            #                                                                              cent_allclass2, track_bboxes,
            #                                                                              track_bboxes2, matched_ids,
            #                                                                              det_bboxes, det_bboxes2,
            #                                                                              image2, coID_confirme, thres=50, iou_thr=args.xview_iou_thr, center_thr=args.xview_center_thr)
            
            
            # track_bboxes, track_bboxes2, matched_ids, flag, coID_confirme = same_target_refresh_same_ID(
            #     A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner,
            #     B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner,
            #     f1, f2,
            #     track_bboxes, track_bboxes2,
            #     matched_ids,
            #     det_bboxes=det_bboxes,
            #     det_bboxes2=det_bboxes2,
            #     image1=image1,
            #     image2=image2,
            #     coID_confirme=coID_confirme,
            #     thres=100
            # )

            # 2026年1月25日改成如下所示。todo
            pre_oldid_track_bboxes = track_bboxes.copy()
            pre_oldid_track_bboxes2 = track_bboxes2.copy()
            if (not args.disable_cip) and args.xview_enable_oldid:
                diag_stats['cip_oldid_calls'] += 1
                track_bboxes, track_bboxes2, matched_ids, flag, coID_confirme = same_target_refresh_same_ID(
                    A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner,
                    B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner,
                    f1, f2, track_bboxes, track_bboxes2, matched_ids,
                    det_bboxes=det_bboxes, det_bboxes2=det_bboxes2,
                    image1=image1, image2=image2, coID_confirme=coID_confirme,
                    thres=args.xview_oldid_thres, iou_thr=args.xview_iou_thr, center_thr=args.xview_center_thr
                )
                diag_stats['cip_override_oldid'] += _count_id_overrides(pre_oldid_track_bboxes, track_bboxes)
                diag_stats['cip_override_oldid'] += _count_id_overrides(pre_oldid_track_bboxes2, track_bboxes2)
            diag_stats['cip_pairs_after_oldid'] += len(matched_ids)






            # ################supplyment###########################supplyment#############supplyment#############supplyment#############supplyment########
            matched_ids, pts_src, pts_dst, A_new_ID, A_pts, A_pts_corner, B_new_ID, B_pts, B_pts_corner, \
                A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner, B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner \
                = get_matched_ids(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2, corner_allclass,
                                  corner_allclass2, A_max_id, B_max_id, coID_confirme)
            # for dots in A_old_not_matched_pts:
            #     cv2.circle(image1, (int(dots[0]), int(dots[1])), 5, (36, 23, 112), 9)
            #     cv2.imshow("fksoadf27", image1)
                # cv2.waitKey(10)
            # for dots in B_old_not_matched_pts:
            #     cv2.circle(image2, (int(dots[0]), int(dots[1])), 5, (36, 23, 112), 9)
            #     cv2.imshow("fksoadf28", image2)
            #     cv2.waitKey(10)

            pre_supp_track_bboxes = track_bboxes.copy()
            pre_supp_track_bboxes2 = track_bboxes2.copy()
            if not args.disable_cip:
                diag_stats['cip_supp_calls'] += 2
                track_bboxes, track_bboxes2, matched_ids, flag, coID_confirme, supplement_bbox2 = not_matched_supplement(A_old_not_matched_ids,
                    A_old_not_matched_pts,
                    A_old_not_matched_pts_corner,
                    f1,
                    cent_allclass2, track_bboxes,
                    track_bboxes2, matched_ids,
                    det_bboxes, det_bboxes2,
                    image2, coID_confirme, supplement_bbox2, thres=args.supplement_thres)
                track_bboxes2, track_bboxes, matched_ids, flag, coID_confirme, supplement_bbox = not_matched_supplement(
                    B_old_not_matched_ids,
                    B_old_not_matched_pts,
                    B_old_not_matched_pts_corner,
                    f2,
                    cent_allclass2, track_bboxes2, track_bboxes,
                    matched_ids, det_bboxes2, det_bboxes,
                    image1, coID_confirme, supplement_bbox, thres=args.supplement_thres)
                diag_stats['cip_override_supp'] += _count_id_overrides(pre_supp_track_bboxes, track_bboxes)
                diag_stats['cip_override_supp'] += _count_id_overrides(pre_supp_track_bboxes2, track_bboxes2)
            diag_stats['cip_pairs_after_supp'] += len(matched_ids)
            # #######################################################supplyment#############supplyment#############supplyment#############supplyment########
            # 
            # 
            # # 计算追踪目标中心点，进而计算两机间变换矩阵
            # cent_allclass, corner_allclass = calculate_cent_corner_pst(image1,
            #                                                            track_bboxes)  # corner_allclass:ndarray 2n*2
            # cent_allclass2, corner_allclass2 = calculate_cent_corner_pst(image2,
            #                                                              track_bboxes2)  # cent_allclass:ndarray n*2
            # A_max_id = max(A_max_id, max(track_bboxes[:, 0]))
            # B_max_id = max(B_max_id, max(track_bboxes2[:, 0]))
            # matched_ids, pts_src, pts_dst, A_new_ID, A_pts, A_pts_corner, B_new_ID, B_pts, B_pts_corner, \
            # A_old_not_matched_ids, A_old_not_matched_pts, A_old_not_matched_pts_corner, B_old_not_matched_ids, B_old_not_matched_pts, B_old_not_matched_pts_corner \
            #     = get_matched_ids(track_bboxes, track_bboxes2, cent_allclass, cent_allclass2, corner_allclass,
            #                       corner_allclass2, A_max_id, B_max_id)
            # track_bboxes2, track_bboxes, matched_ids, flag = same_target_refresh_same_ID(B_old_not_matched_ids,
            #                                                                              B_old_not_matched_pts,
            #                                                                              B_old_not_matched_pts_corner,
            #                                                                              f2,
            #                                                                              cent_allclass,
            #                                                                              track_bboxes2,
            #                                                                              track_bboxes, matched_ids,
            #                                                                              det_bboxes2, det_bboxes,
            #                                                                              image1, thres=args.xview_oldid_thres, iou_thr=args.xview_iou_thr, center_thr=args.xview_center_thr)
            # # 两个检测框中低置信度的共同目标补充进来：det_bboxes， det_bboxes2

            
            # (optional) Recover missed tracks using low-confidence detections across views.
            # This usually helps recall (MOTA) but can introduce ID switches if too aggressive.
            if args.enable_lowconf_refresh and not args.disable_cip:
                diag_stats['cip_lowconf_calls'] += 1
                max_id = max(A_max_id, B_max_id)
                track_bboxes, track_bboxes2, matched_ids = low_confidence_target_refresh_same_ID(
                    det_bboxes, det_bboxes2,
                    track_bboxes, track_bboxes2,
                    matched_ids, max_id,
                    image1, image2, f1,
                    track_bboxes_old, track_bboxes2_old
                )
                result['track_bboxes'][0] = track_bboxes
                result2['track_bboxes'][0] = track_bboxes2

            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            if len(track_bboxes) != 0:
                A_max_id = max(A_max_id, max(track_bboxes[:, 0]))
                B_max_id = max(B_max_id, max(track_bboxes2[:, 0]))
            # !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
            # ############NMS##########################NMS##########################NMS##########
            thresh = args.nms_thr
            # print(len(track_bboxes))
            track_bboxes = all_nms(track_bboxes, thresh)
            # print("2", track_bboxes)
            track_bboxes2 = all_nms(track_bboxes2, thresh)
            # #############NMS##########################NMS##########################NMS##########

            # 更新result
            result['track_bboxes'][0] = track_bboxes
            result2['track_bboxes'][0] = track_bboxes2
            track_bboxes_old = track_bboxes.copy()
            track_bboxes2_old = track_bboxes2.copy()
            if len(track_bboxes) != 0 and len(track_bboxes2) != 0:
                ids_a = [int(v) for v in track_bboxes[:, 0].tolist()]
                ids_b = [int(v) for v in track_bboxes2[:, 0].tolist()]
                index_b = {tid: idx for idx, tid in enumerate(ids_b)}
                centers_a = np.stack([
                    (track_bboxes[:, 1] + track_bboxes[:, 3]) * 0.5,
                    (track_bboxes[:, 2] + track_bboxes[:, 4]) * 0.5
                ], axis=1)
                centers_b = np.stack([
                    (track_bboxes2[:, 1] + track_bboxes2[:, 3]) * 0.5,
                    (track_bboxes2[:, 2] + track_bboxes2[:, 4]) * 0.5
                ], axis=1)
                proj_a2b = _project_points(f1, centers_a)
                next_prev_proj_centers = {}
                for idx_a, tid in enumerate(ids_a):
                    if tid not in index_b:
                        continue
                    idx_b = index_b[tid]
                    residual = float(np.linalg.norm(proj_a2b[idx_a] - centers_b[idx_b]))
                    diag_stats['tsg_residual_count'] += 1
                    diag_stats['tsg_residual_sum'] += residual
                    diag_stats['tsg_residual_sumsq'] += residual * residual
                    if tid in prev_proj_centers_a2b:
                        jitter = float(np.linalg.norm(proj_a2b[idx_a] - prev_proj_centers_a2b[tid]))
                        diag_stats['tsg_jitter_count'] += 1
                        diag_stats['tsg_jitter_sum'] += jitter
                        diag_stats['tsg_jitter_sumsq'] += jitter * jitter
                    next_prev_proj_centers[tid] = proj_a2b[idx_a]
                prev_proj_centers_a2b = next_prev_proj_centers
            else:
                prev_proj_centers_a2b = {}

            # '''
            bboxes1 = torch.tensor(track_bboxes[:, 1:5], dtype=torch.long)
            ids1 = torch.tensor(track_bboxes[:, 0], dtype=torch.long)
            labels1 = torch.zeros_like(torch.tensor(track_bboxes[:, 0]))
            # labels1 = torch.tensor(track_bboxes[:, 0])

            bboxes2 = torch.tensor(track_bboxes2[:, 1:5], dtype=torch.long)
            ids2 = torch.tensor(track_bboxes2[:, 0], dtype=torch.long)
            labels2 = torch.zeros_like(torch.tensor(track_bboxes2[:, 0]))
            # labels2 = torch.zeros_like(torch.tensor(track_bboxes2[:, 0]))
            #####################################################################

            result_dict["frame={}".format(i)] = track_bboxes[:, 0:5].tolist()
            result_dict2["frame={}".format(i)] = track_bboxes2[:, 0:5].tolist()
            
            # ***********************************************
            if len(supplement_bbox) != 0:
                supplement_dict["frame={}".format(i)] = supplement_bbox[:, 0:5].tolist()
            if len(supplement_bbox2) != 0:
                supplement_dict2["frame={}".format(i)] = supplement_bbox2[:, 0:5].tolist()
            # print("result_dict", result_dict)
            # ***********************************************

            # '''
            if args.output is not None:
                if IN_VIDEO or OUT_VIDEO:
                    out_file = osp.join(out_path, f'{i:06d}.jpg')
                    out_file2 = osp.join(out_path2, f'{i:06d}.jpg')
                else:
                    out_file = osp.join(out_path, img.rsplit(os.sep, 1)[-1])
                    out_file2 = osp.join(out_path2, img.rsplit(os.sep, 1)[-1])
            else:
                out_file = None
            if not args.skip_vis:
                model.show_result(
                    img,
                    result,
                    score_thr=args.score_thr,
                    show=args.show,
                    wait_time=int(1000. / fps) if fps else 0,
                    out_file=out_file,
                    backend=args.backend)
                model2.show_result(
                    img2,
                    result2,
                    score_thr=args.score_thr,
                    show=args.show,
                    wait_time=int(1000. / fps) if fps else 0,
                    out_file=out_file2,
                    backend=args.backend)
            # '''
            prog_bar.update()
        
        
        time_end = time.time()
        method = args.method
        # method = "NMS-one_carafe_bytetrack_full_mdmt"
        json_dir = "{}/{}/".format(args.result_dir, method)
        if not os.path.exists(json_dir):
            os.makedirs(json_dir)

        with open("{0}/{1}.json".format(json_dir, sequence1), "w") as f:
            json.dump(result_dict, f, indent=4)
            print("输出文件A写入完成！")
        with open("{0}/{1}.json".format(json_dir, sequence2), "w") as f2:
            json.dump(result_dict2, f2, indent=4)
            print("输出文件B写入完成！")
        with open("{0}/time.txt".format(json_dir), "a") as f3:
            f3.write("{} time consume :{}\n".format(sequence1, time_end-time_start))
            print("输出文件time.txt写入完成！")
            
        # with open("./json_resultfiles2/supplement_supplement/{0}/{1}.json".format(method, sequence1), "w") as f5:
        #     json.dump(supplement_dict, f5, indent=4)
        #     print("输出文件zengjiaA写入完成！")
        # with open("./json_resultfiles2/supplement_supplement/{0}/{1}.json".format(method, sequence2), "w") as f6:
        #     json.dump(supplement_dict2, f6, indent=4)
        #     print("输出文件zengjiaB写入完成！")

        # '''
        if args.output and OUT_VIDEO:
            print(f'making the output video at {args.output} with a FPS of {fps}')
            if not args.skip_vis:
                mmcv.frames2video(out_path, args.output, fps=fps, fourcc='mp4v')
            if not args.skip_vis:
                mmcv.frames2video(out_path2, args.output2, fps=fps, fourcc='mp4v')
            out_dir.cleanup()
        # '''
    time_end_all = time.time()
    with open("{0}/time.txt".format(json_dir), "a") as f3:
        f3.write("ALL time consume :{}\n".format(time_end_all-time_start_all))
    pmcp_edge_drop = (diag_stats['pmcp_edges_before'] - diag_stats['pmcp_edges_after']) / diag_stats['pmcp_edges_before'] if diag_stats['pmcp_edges_before'] > 0 else 0.0
    pmcp_src_conflict_drop = (diag_stats['pmcp_src_conflicts_before'] - diag_stats['pmcp_src_conflicts_after']) / diag_stats['pmcp_src_conflicts_before'] if diag_stats['pmcp_src_conflicts_before'] > 0 else 0.0
    pmcp_dst_conflict_drop = (diag_stats['pmcp_dst_conflicts_before'] - diag_stats['pmcp_dst_conflicts_after']) / diag_stats['pmcp_dst_conflicts_before'] if diag_stats['pmcp_dst_conflicts_before'] > 0 else 0.0
    tsg_residual_mean = diag_stats['tsg_residual_sum'] / diag_stats['tsg_residual_count'] if diag_stats['tsg_residual_count'] > 0 else 0.0
    tsg_residual_var = diag_stats['tsg_residual_sumsq'] / diag_stats['tsg_residual_count'] - tsg_residual_mean * tsg_residual_mean if diag_stats['tsg_residual_count'] > 0 else 0.0
    tsg_residual_std = np.sqrt(max(tsg_residual_var, 0.0))
    tsg_jitter_mean = diag_stats['tsg_jitter_sum'] / diag_stats['tsg_jitter_count'] if diag_stats['tsg_jitter_count'] > 0 else 0.0
    tsg_jitter_var = diag_stats['tsg_jitter_sumsq'] / diag_stats['tsg_jitter_count'] - tsg_jitter_mean * tsg_jitter_mean if diag_stats['tsg_jitter_count'] > 0 else 0.0
    tsg_jitter_std = np.sqrt(max(tsg_jitter_var, 0.0))
    print("[ABLATION] mode={}".format('+'.join(ablation_flags)))
    print("[DIAG][PMCP] enabled={} frames={} boxes_before={} boxes_after={} removed={} edges_before={} edges_after={} src_conf_before={} src_conf_after={} dst_conf_before={} dst_conf_after={} edge_drop={:.6f} src_conf_drop={:.6f} dst_conf_drop={:.6f}".format(
        int(args.nms_before_match and not args.disable_pmcp),
        diag_stats['pmcp_frames'],
        diag_stats['pmcp_boxes_before'],
        diag_stats['pmcp_boxes_after'],
        diag_stats['pmcp_removed'],
        diag_stats['pmcp_edges_before'],
        diag_stats['pmcp_edges_after'],
        diag_stats['pmcp_src_conflicts_before'],
        diag_stats['pmcp_src_conflicts_after'],
        diag_stats['pmcp_dst_conflicts_before'],
        diag_stats['pmcp_dst_conflicts_after'],
        pmcp_edge_drop,
        pmcp_src_conflict_drop,
        pmcp_dst_conflict_drop))
    print("[DIAG][TSG] enabled={} fwd_updates={} fwd_reuse={} bwd_updates={} bwd_reuse={} fwd_corr={} bwd_corr={} residual_mean={:.6f} residual_std={:.6f} jitter_mean={:.6f} jitter_std={:.6f}".format(
        int(not args.disable_tsg),
        diag_stats['tsg_forward_updates'],
        diag_stats['tsg_forward_reuse'],
        diag_stats['tsg_backward_updates'],
        diag_stats['tsg_backward_reuse'],
        diag_stats['tsg_forward_corr'],
        diag_stats['tsg_backward_corr'],
        tsg_residual_mean,
        tsg_residual_std,
        tsg_jitter_mean,
        tsg_jitter_std))
    print("[DIAG][CIP] enabled={} pairs_before={} pairs_after_ab={} pairs_after_oldid={} pairs_after_supp={} oldid_calls={} supp_calls={} lowconf_calls={} override_ab={} override_oldid={} override_supp={}".format(
        int(not args.disable_cip),
        diag_stats['cip_pairs_before'],
        diag_stats['cip_pairs_after_ab'],
        diag_stats['cip_pairs_after_oldid'],
        diag_stats['cip_pairs_after_supp'],
        diag_stats['cip_oldid_calls'],
        diag_stats['cip_supp_calls'],
        diag_stats['cip_lowconf_calls'],
        diag_stats['cip_override_ab'],
        diag_stats['cip_override_oldid'],
        diag_stats['cip_override_supp']))



if __name__ == '__main__':
    main()
