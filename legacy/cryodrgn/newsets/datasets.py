"""New CFTR datasets (2026-11-07): the heteroref particle sets in data/ that are NOT the J4001 (gP25) or J399 (hP7) particles"""
D = "/data/hCFTR/mae2183/cryoem-classification/data"
R = "/data/hCFTR/mae2183/cryoem-classification/results_cryodrgn"
V1 = "/mnt/nfs_HuntLabSynologyDS3622CryoEM_V1/hCFTR/cryoSPARC"

SETS = {
    "J4624_eP37_WT_T2a": dict(
        project="P5",
        project_dir=f"{V1}/CS-hcftr-wt-t2a-from-ep37",
        multi=f"{D}/eP37W32_J4624/cryosparc_P37_J4624_00062_particles_alignments3D_multi.cs",
        passthrough=[f"{D}/eP37W32_J4624/cryosparc_P37_J4624_passthrough_particles_all_classes_{k}.cs"
                     for k in ("blob", "ctf", "alignments3D", "location")],
        stack_root=f"{V1}/CS-hcftr-wt-t2a-from-ep37/imports/jobs/J4624_hetero_refine/J4624_particles_all_classes",
        init_volume=f"{D}/eP37W32_J4624/heteroref_volumes/cryosparc_P37_J4624_class_08_00062_volume_sharp.mrc",
        heteroref="J4624"),
    "J2708_eP30_F508del_E1371W": dict(
        project="P6",
        project_dir=f"{V1}/CS-hcftr-f508del-from-ep30/CS-hcftr-f508del-e1371w-6ss-from-ep30",
        multi=f"{D}/eP30W12_J2708/cryosparc_P30_J2708_00042_particles_alignments3D_multi.cs",
        passthrough=[f"{D}/eP30W12_J2708/cryosparc_P30_J2708_passthrough_particles_all_classes_{k}.cs"
                     for k in ("blob", "ctf", "alignments3D", "location")],
        stack_root=f"{V1}/CS-hcftr-f508del-from-ep30/CS-hcftr-f508del-e1371w-6ss-from-ep30/imports/jobs/J2760_particle_sets/J2760_split_0",
        init_volume=f"{D}/eP30W12_J2708/3DVA_full_protein_mask_4.5Å_J2019_NU/cryosparc_P30_J2025_map.mrc",
        heteroref="J2708"),
    "J207_hP12_IDOR4": dict(
        project="P12",
        project_dir="/mnt/nfs_HuntLabSynologyDS3622CryoEM_V2/hCFTR/cS/CS-hcftr-m26may26f-idor4",
        multi=f"{D}/hP12W2_J207/cryosparc_P12_J207_particles_alignments3D_multi.cs",
        passthrough=[f"{D}/hP12W2_J207/cryosparc_P12_J207_passthrough_particles_all_classes_{k}.cs"
                     for k in ("blob", "ctf", "location")],
        stack_root="/mnt/nfs_HuntLabSynologyDS3622CryoEM_V2/hCFTR/cS/CS-hcftr-m26may26f-idor4",
        init_volume="/mnt/nfs_HuntLabSynologyDS3622CryoEM_V2/hCFTR/cS/CS-hcftr-m26may26f-idor4/J106/J106_008_volume_map.mrc",
        heteroref="J207"),
}
FIRST_PROTEIN_CLASS = 6
SEED = 44688
