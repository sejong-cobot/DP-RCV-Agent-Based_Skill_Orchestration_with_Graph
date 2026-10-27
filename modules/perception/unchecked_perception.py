"""Observed SAM3 -> rule -> FoundationPose/RGB-D fitting -> raw GraspGen.

This mode does not accept, certify or retry learned proposals. Source RGB-D
locally fits the learned pose without quality acceptance. Top decomposition
also supplies the source ordering rule. Neither
simulator object state nor the outcome of a previous commanded move is an input.
"""
import functools
import json
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
from foundation_pose import DEFAULT_MODEL, FoundationPoseEstimator
from perception import Perception, in_zone
from perception_evidence import PerceptionEvidence, array_hash
from sam3_service import Sam3Service
from suction_grasp import SuctionGraspEstimator, dumpable


def measure_top(points):
    """Measure a top rectangle without visibility/tilt/dimension acceptance."""
    points = np.asarray(points, dtype=float)
    z = float(np.percentile(points[:, 2], 94))
    top = points[np.abs(points[:, 2] - z) < .017]
    coef = np.linalg.lstsq(np.c_[top[:, :2], np.ones(len(top))], top[:, 2], rcond=None)[0]
    normal = np.array([-coef[0], -coef[1], 1.])
    normal /= np.linalg.norm(normal)
    rect = cv2.minAreaRect(np.ascontiguousarray(top[:, :2], dtype=np.float32))
    corners = cv2.boxPoints(rect)
    edges = np.roll(corners, -1, axis=0) - corners
    edge = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    axis = edge / max(float(np.linalg.norm(edge)), np.finfo(float).eps)
    x = np.array([*axis, coef[:2] @ axis])
    x /= max(float(np.linalg.norm(x)), np.finfo(float).eps)
    center = np.r_[rect[0], coef[:2] @ rect[0] + coef[2]]
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(normal, x), normal))
    pose[:3, 3] = center
    length, width = sorted(rect[1], reverse=True)
    return dict(pose=pose, top=center, size=np.array([length, width, 0.]), normal=normal,
                visible_points=len(points), plane_rms_m=float(np.std(top[:, 2] -
                    np.c_[top[:, :2], np.ones(len(top))] @ coef)), validation_performed=False)


class UncheckedPerception:
    """A session owns one persistent semantic, pose and grasp model service."""
    def __init__(self, output, recipe=None):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.recipe = dict(recipe or {})
        self.model_residency = self.recipe.get('model_residency', 'resident')
        self._model_sessions = {}
        self.evidence = PerceptionEvidence(self.output / 'evidence',
                                          asynchronous=bool(self.recipe.get('perception_fast', False)))
        self.inference_lock = threading.RLock()
        self.sam3_service = self.pose_estimator = self.grasp_estimator = None
        self.index = 0
        self.events = []
        self.calls = {}
        self.timings = []
        self._selection_context = None

    def _model_output(self, name):
        if self.model_residency != 'phased':
            return self.output / name
        index = self._model_sessions.get(name, 0)
        self._model_sessions[name] = index + 1
        return self.output / name / f'session_{index:04d}'

    @contextmanager
    def _model_phase(self, name):
        """In phased mode the inference result survives; GPU services do not."""
        attributes = {'sam3': 'sam3_service', 'foundationpose': 'pose_estimator',
                      'graspgen': 'grasp_estimator'}
        attribute = attributes[name]
        started = time.perf_counter()
        try:
            yield {'sam3': self._ensure_sam3, 'foundationpose': self._ensure_pose,
                   'graspgen': self._ensure_grasp}[name]()
        finally:
            if self.model_residency == 'phased':
                service = getattr(self, attribute)
                if service is not None:
                    service.close()
                    setattr(self, attribute, None)
                    with (self.output / 'model_residency.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(model=name, event='released',
                            wall_seconds=time.perf_counter()-started,
                            session=self._model_sessions.get(name, 1)-1,
                            wall_time_s=time.time()))+'\n')

    def _ensure_sam3(self):
        if self.sam3_service is None:
            self.sam3_service = Sam3Service(self._model_output('sam3'), python=self.recipe['sam3_python'],
                repo=self.recipe['sam3_repo'], checkpoint=self.recipe['sam3_checkpoint'],
                confidence_threshold=float(self.recipe.get('sam3_confidence_threshold', .5)), validation_mode='none')
        return self.sam3_service

    def _ensure_pose(self):
        if self.pose_estimator is None:
            self.pose_estimator = FoundationPoseEstimator(self._model_output('foundationpose'),
                self.recipe.get('pose_model_manifest') or DEFAULT_MODEL, validation_mode='none')
        return self.pose_estimator

    def _ensure_grasp(self):
        if self.grasp_estimator is None:
            self.grasp_estimator = SuctionGraspEstimator(self._model_output('graspgen'), kin=None,
                num_grasps=int(self.recipe.get('graspgen_num_grasps', 4096)),
                seed=int(self.recipe.get('graspgen_seed', 0)),
                model_profile=self.recipe.get('graspgen_model_profile', 'finetuned_six_cup_v1'),
                training_run=self.recipe.get('graspgen_training_run'), validation_mode='none')
        return self.grasp_estimator

    def prewarm_models(self):
        with self.inference_lock:
            if self.model_residency == 'phased':
                return dict(semantic_backend='sam3', validation_mode='none',
                            model_residency='phased', deferred_until_skill=True)
            return dict(semantic_backend='sam3', validation_mode='none',
                        sam3=self._ensure_sam3().prewarm(), foundationpose=self._ensure_pose().prewarm(),
                        graspgen=self._ensure_grasp().prewarm())

    def call(self, name, fn, **kwargs):
        value = self.evidence.call(name, fn, **kwargs)
        self.calls[name] = self.calls.get(name, 0) + 1
        self.timings.append(dict(tool=name, seconds=self.evidence.last_duration_s))
        return value

    def _proposals(self, frame, semantic):
        xyz = Perception.organized_points(frame)
        valid = (frame['depth'] > 0) & np.isfinite(xyz).all(axis=-1)
        if self.recipe.get('source_zone_xy') is not None:
            valid &= in_zone(xyz, self.recipe['source_zone_xy'])
        result, seen = [], set()
        cache = {}
        luminance = np.asarray(frame['rgb'], dtype=np.float32).mean(axis=-1)
        refine = functools.partial(Perception.top_components, _luminance=luminance, _cache=cache)
        for index, mask in enumerate(semantic['masks']):
            components = self.call('carton.refine_top_depth_components', refine,
                xyz=xyz, valid=valid, semantic_mask=mask, rgb=frame['rgb'])
            for component in components:
                key = array_hash(component)
                if key in seen:  # The same observed connected component is one rule candidate.
                    continue
                seen.add(key)
                obj = self.call('carton.measure_visible_top_unchecked', measure_top,
                                points=xyz[valid & (component > 0)])
                x, y, w, h = cv2.boundingRect(component)
                obj.update(mask=component, bbox=np.array([x, y, x+w, y+h]),
                    score=float(semantic['scores'][index]), camera='source', sam3_instance_index=index,
                    sam_seed_bbox=np.asarray(semantic['boxes'][index]).tolist())
                result.append(obj)
        return result

    def _context_for(self, phase):
        """Check API call order, without accepting or verifying model output."""
        context = self._selection_context
        if context is None or context['phase'] != phase:
            actual = None if context is None else context['phase']
            raise RuntimeError(f'Perception stage requires {phase!r} context; got {actual!r}')
        return context

    def segment(self, observation):
        """Run SAM3 once on the delivered source frame and retain its result."""
        with self.inference_lock:
            # A new source observation must never inherit an earlier target.
            self._selection_context = None
            frame = {key: observation['cameras']['source'][key]
                     for key in ('rgb', 'depth', 'intrinsics', 'camera_to_base')}
            timestamp = observation['timestamp_s']
            label = f'source_{self.index:02d}_unchecked'
            self.index += 1
            with self._model_phase('sam3') as service, self.evidence.capture(frame, label, timestamp):
                semantic = self.call('sam3.segment_text', service.segment_text,
                                     image=frame['rgb'], prompt='cardboard box', validation_mode='none')
            self._selection_context = dict(phase='segmented', frame=frame, timestamp=timestamp,
                                           label=label, semantic=semantic)
            return dumpable(dict(label=label, timestamp_s=timestamp,
                semantic_instances=len(semantic['masks']),
                sam3_inference_index=semantic['receipt']['inference_index'],
                validation_performed=False))

    def select_target(self):
        """Apply the existing highest-layer/nearest rule to the stored frame."""
        with self.inference_lock:
            context = self._context_for('segmented')
            frame, semantic = context['frame'], context['semantic']
            with self.evidence.capture(frame, context['label'], context['timestamp']):
                proposals = self._proposals(frame, semantic)
                if not proposals:
                    raise RuntimeError('SAM3/RGB-D produced no measured source proposal; no retry or fabricated pose')
                highest = max(float(obj['top'][2]) for obj in proposals)
                band = float(self.recipe.get('source_layer_band_m', .025))
                ordered = sorted((obj for obj in proposals if obj['top'][2] > highest - band),
                                 key=lambda obj: (float(np.linalg.norm(obj['top'][:2])), *obj['top']))
                selected_proposal_index = next(index for index, obj in enumerate(proposals) if obj is ordered[0])
                selected = dict(ordered[0])
                selected['measured_top'] = selected['top'].copy()
                self.evidence.result('carton.rule_selection_unchecked', dict(
                    selection_policy='fixed_top_nearest', selected_instance_index=selected['sam3_instance_index'],
                    observed_proposals=proposals, highest_visible_top_m=highest, layer_band_m=band,
                    validation_performed=False))
            context.update(phase='selected', proposals=proposals, selected=selected,
                           selected_proposal_index=selected_proposal_index)
            return dumpable(dict(selected_proposal_index=selected_proposal_index,
                selected_sam3_instance_index=selected['sam3_instance_index'],
                observed_proposals=len(proposals), highest_visible_top_m=highest,
                layer_band_m=band, selection_policy='fixed_top_nearest',
                timestamp_s=context['timestamp'], validation_performed=False))

    def estimate_pose(self):
        """Estimate the selected target's pose from the same stored source frame."""
        with self.inference_lock:
            context = self._context_for('selected')
            frame, selected = context['frame'], context['selected']
            with self._model_phase('foundationpose') as service, self.evidence.capture(frame, context['label'], context['timestamp']):
                pose = self.call('foundationpose.register_unchecked', service.register_unchecked,
                    frame=frame, mask=selected['mask'], dimensions_xy=selected['size'][:2],
                    label=context['label'])
                selected.update(pose)
                selected.update(top=pose['pose'][:3, 3].copy(), normal=pose['pose'][:3, 2].copy(),
                                size=pose['model_dimensions_m'].copy())
            context.update(phase='posed', pose=pose)
            return dumpable(dict(selected_proposal_index=context['selected_proposal_index'],
                model_id=selected['model_id'], object_pose_base=pose['pose'],
                foundationpose_event=pose['foundationpose_event'],
                timestamp_s=context['timestamp'], validation_performed=False))

    def estimate_grasp(self):
        """Return the former select() result after one GraspGen inference."""
        with self.inference_lock:
            context = self._context_for('posed')
            frame, label, timestamp = context['frame'], context['label'], context['timestamp']
            selected, proposals = context['selected'], context['proposals']
            semantic, pose = context['semantic'], context['pose']
            recording_candidates = None
            with self._model_phase('graspgen') as service, self.evidence.capture(frame, label, timestamp):
                estimate = service.estimate_unchecked
                if 'action_recording' in self.recipe:
                    def estimate(**kwargs):
                        nonlocal recording_candidates
                        value = service.estimate_unchecked(**kwargs, record_candidates=True)
                        # The candidate set belongs to the dedicated action log.
                        # Strip it before self.call/evidence serialize the normal
                        # grasp result, so instrumentation does not duplicate it.
                        recording_candidates = value.pop('recording_candidates')
                        return value
                grasp = self.call('graspgen.suction_pose_unchecked', estimate,
                                 frame=frame, obj=selected, label=label, timestamp_s=timestamp)
                result = dict(selected=selected, proposals=proposals, scene_proposals=proposals,
                              selected_proposal_index=context['selected_proposal_index'],
                              semantic_result=semantic, grasp_tcp_pose=grasp['contact_tcp_pose'], grasp=grasp,
                              cup_mask=grasp['cup_mask'], score=grasp['score'], validation_performed=False,
                              validation_mode='none', selection_policy='fixed_top_nearest', timestamp_s=timestamp,
                              evidence=dict(sam3_inference_index=semantic['receipt']['inference_index'],
                                            foundationpose_event=pose['foundationpose_event'],
                                            graspgen_event=grasp['event_index']))
                self.evidence.result('perception.selection_unchecked', result)
            summary = dict(label=label, timestamp_s=timestamp, validation_performed=False,
                           selection_policy='fixed_top_nearest', model_id=selected['model_id'],
                           selected_sam3_instance_index=selected['sam3_instance_index'],
                           selected_grasp_candidate_id=grasp['candidate_id'], score=grasp['score'],
                           evidence=result['evidence'])
            self.events.append(summary)
            with (self.output/'unchecked_selection.jsonl').open('a') as stream:
                stream.write(json.dumps(dumpable(summary))+'\n')
            context.update(phase='grasped')
            if recording_candidates is not None:
                result['recording_candidates'] = recording_candidates
            return result

    def select(self, observation):
        """Compatibility path using the same four stages without extra inference."""
        with self.inference_lock:
            self.segment(observation)
            self.select_target()
            self.estimate_pose()
            return self.estimate_grasp()

    def close(self):
        for service in (self.sam3_service, self.pose_estimator, self.grasp_estimator):
            if service is not None and hasattr(service, 'close'):
                service.close()
        self.evidence.close()
