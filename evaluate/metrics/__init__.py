"""Per-metric offline evaluators backed by --ck-dir (or EVAL_CK_DIR / experiment/ck)."""

METRIC_REGISTRY = {
    "subject_consistency": "01_subject_consistency_dino",
    "background_consistency": "02_background_consistency_clip_b32",
    "aesthetic_quality": "03_aesthetic_quality_laion",
    "imaging_quality_and_iq_drift": "04_imaging_quality_musiq",
    "motion_smoothness": "05_motion_smoothness_amt",
    "dynamic_degree": "06_dynamic_degree_raft",
    "temporal_flickering_ssim_hsv": "07_temporal_flickering_ssim_hsv",
    "clip_align_and_switch_dir": "08_prompt_switch_clip_vit_l14",
    "viclip_score": "09_video_text_viclip",
    "edit_locality_and_entity_reentry": "10_edit_locality_grounding_dino",
    "unintended_change_dreamsim": "12_unintended_change_owlv2_dreamsim",
    "boundary_lpips": "13_boundary_continuity_lpips",
    "vlm_switch_achievement": "14_vlm_judge_qwen3_vl_8b",
}
