import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from ..types import ConfigField, FieldDependency, FieldType, ImportanceLevel, ValidationRule, ValidationRuleType

if TYPE_CHECKING:
    from ..registry import FieldRegistry


logger = logging.getLogger(__name__)


def register_logging_fields(registry: "FieldRegistry") -> None:
    """Add logging and monitoring fields."""
    # Report To
    registry._add_field(
        ConfigField(
            name="report_to",
            arg_name="--report_to",
            ui_label="Logging Platform",
            field_type=FieldType.SELECT,
            tab="basic",
            section="project_settings",
            default_value="none",
            choices=[
                {"value": "tensorboard", "label": "TensorBoard"},
                {"value": "wandb", "label": "Weights & Biases"},
                {"value": "swanlab", "label": "SwanLab"},
                {"value": "comet_ml", "label": "Comet ML"},
                {"value": "custom-tracker", "label": "Custom Tracker"},
                {"value": "all", "label": "All Platforms"},
                {"value": "none", "label": "None"},
            ],
            help_text="Where to log training metrics",
            tooltip="WandB provides cloud logging. TensorBoard is local. 'All' logs to all configured platforms.",
            importance=ImportanceLevel.IMPORTANT,
            order=1,
            documentation="OPTIONS.md#--report_to",
        )
    )

    registry._add_field(
        ConfigField(
            name="custom_tracker",
            arg_name="--custom_tracker",
            ui_label="Custom Tracker Module",
            field_type=FieldType.TEXT,
            tab="basic",
            section="project_settings",
            subsection="advanced",
            default_value=None,
            placeholder="my_tracker",
            help_text="Module filename inside simpletuner/custom-trackers (without .py) used when report_to=custom-tracker.",
            tooltip="Example: my_tracker.py -> --custom_tracker=my_tracker. The module must define a GeneralTracker subclass.",
            importance=ImportanceLevel.ADVANCED,
            order=2,
            dependencies=[FieldDependency(field="report_to", operator="equals", value="custom-tracker", action="show")],
            validation_rules=[
                ValidationRule(
                    ValidationRuleType.PATTERN,
                    value=r"^[A-Za-z_][A-Za-z0-9_]*$",
                    message="Use a valid Python module name (letters, numbers, underscores).",
                )
            ],
        )
    )

    wandb_dependency = [
        FieldDependency(field="report_to", operator="in", values=["wandb", "all"], action="show")
    ]
    checkpoint_artifact_dependency = [
        FieldDependency(field="wandb_artifact_upload_checkpoints", operator="equals", value=True, action="show")
    ]
    retirement_dependency = [
        FieldDependency(
            field="wandb_artifact_delete_local_after_upload", operator="equals", value=True, action="show"
        )
    ]
    wandb_fields = (
        ConfigField(
            name="wandb_failure_policy",
            arg_name="--wandb_failure_policy",
            ui_label="W&B Failure Policy",
            field_type=FieldType.SELECT,
            tab="publishing",
            section="wandb_artifacts",
            default_value="warn",
            choices=[
                {"value": "warn", "label": "Warn and continue"},
                {"value": "raise", "label": "Stop training"},
                {"value": "disable", "label": "Disable after error"},
            ],
            dependencies=wandb_dependency,
            help_text="Choose how W&B metric, media, and artifact failures affect training.",
            tooltip="Warn continues with a visible error; raise stops; disable stops further W&B emissions after an error.",
            importance=ImportanceLevel.ADVANCED,
            order=1,
            documentation="OPTIONS.md#--wandb_failure_policy",
        ),
        ConfigField(
            name="wandb_artifact_upload_config",
            arg_name="--wandb_artifact_upload_config",
            ui_label="Upload Redacted Run Configuration",
            field_type=FieldType.CHECKBOX,
            tab="publishing",
            section="wandb_artifacts",
            default_value=False,
            dependencies=wandb_dependency,
            help_text="Upload a redacted configuration artifact when the run finishes.",
            tooltip="Secrets, environment values, credentials, and local paths are removed before upload.",
            importance=ImportanceLevel.ADVANCED,
            order=2,
            documentation="OPTIONS.md#--wandb_artifact_upload_config",
        ),
        ConfigField(
            name="wandb_artifact_upload_logs",
            arg_name="--wandb_artifact_upload_logs",
            ui_label="Upload Redacted Run Logs",
            field_type=FieldType.CHECKBOX,
            tab="publishing",
            section="wandb_artifacts",
            default_value=False,
            dependencies=wandb_dependency,
            help_text="Upload bounded, redacted trainer logs when a local runtime log is available.",
            tooltip="Web-launched runs provide stdout.log automatically; CLI runs can set SIMPLETUNER_LOG_FILE.",
            importance=ImportanceLevel.ADVANCED,
            order=3,
            documentation="OPTIONS.md#--wandb_artifact_upload_logs",
        ),
        ConfigField(
            name="wandb_artifact_max_log_bytes",
            arg_name="--wandb_artifact_max_log_bytes",
            ui_label="Maximum W&B Log Artifact Bytes",
            field_type=FieldType.NUMBER,
            tab="publishing",
            section="wandb_artifacts",
            default_value=2 * 1024 * 1024,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=1024, message="Must be at least 1024 bytes")
            ],
            dependencies=[
                FieldDependency(field="wandb_artifact_upload_logs", operator="equals", value=True, action="show")
            ],
            help_text="Maximum source bytes included from each redacted log file.",
            tooltip="Larger logs are truncated after this many source bytes.",
            importance=ImportanceLevel.ADVANCED,
            order=4,
            documentation="OPTIONS.md#--wandb_artifact_max_log_bytes",
        ),
        ConfigField(
            name="wandb_artifact_upload_checkpoints",
            arg_name="--wandb_artifact_upload_checkpoints",
            ui_label="Upload Checkpoints to W&B",
            field_type=FieldType.CHECKBOX,
            tab="publishing",
            section="wandb_artifacts",
            default_value=False,
            dependencies=wandb_dependency,
            help_text="Upload completed checkpoints through a bounded background queue.",
            tooltip="Only guarded checkpoints with manifests are uploaded; partial checkpoints are rejected.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
            documentation="OPTIONS.md#--wandb_artifact_upload_checkpoints",
        ),
        ConfigField(
            name="wandb_artifact_queue_size",
            arg_name="--wandb_artifact_queue_size",
            ui_label="W&B Checkpoint Queue Size",
            field_type=FieldType.NUMBER,
            tab="publishing",
            section="wandb_artifacts",
            default_value=2,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must be at least 1")],
            dependencies=checkpoint_artifact_dependency,
            help_text="Maximum number of pending checkpoint artifact uploads.",
            tooltip="A bounded queue prevents uploads from consuming unbounded RAM or filesystem references.",
            importance=ImportanceLevel.ADVANCED,
            order=6,
            documentation="OPTIONS.md#--wandb_artifact_queue_size",
        ),
        ConfigField(
            name="wandb_artifact_retries",
            arg_name="--wandb_artifact_retries",
            ui_label="W&B Checkpoint Upload Retries",
            field_type=FieldType.NUMBER,
            tab="publishing",
            section="wandb_artifacts",
            default_value=2,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Must be non-negative")],
            dependencies=checkpoint_artifact_dependency,
            help_text="Number of retries after a checkpoint artifact upload fails.",
            tooltip="Retries use exponential backoff; exhausted failures retain local checkpoints.",
            importance=ImportanceLevel.ADVANCED,
            order=7,
            documentation="OPTIONS.md#--wandb_artifact_retries",
        ),
        ConfigField(
            name="wandb_artifact_retry_delay_seconds",
            arg_name="--wandb_artifact_retry_delay_seconds",
            ui_label="W&B Retry Delay",
            field_type=FieldType.NUMBER,
            tab="publishing",
            section="wandb_artifacts",
            default_value=1.0,
            step=0.25,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0.0, message="Must be non-negative")],
            dependencies=checkpoint_artifact_dependency,
            help_text="Initial retry delay in seconds for checkpoint artifacts.",
            tooltip="Each subsequent retry doubles this delay.",
            importance=ImportanceLevel.ADVANCED,
            order=8,
            documentation="OPTIONS.md#--wandb_artifact_retry_delay_seconds",
        ),
        ConfigField(
            name="wandb_artifact_delete_local_after_upload",
            arg_name="--wandb_artifact_delete_local_after_upload",
            ui_label="Retire Verified Local Checkpoints",
            field_type=FieldType.CHECKBOX,
            tab="publishing",
            section="wandb_artifacts",
            default_value=False,
            dependencies=checkpoint_artifact_dependency,
            help_text="Delete eligible old local checkpoints only after a verified W&B commit.",
            tooltip="Advanced opt-in. Resume checkpoints, active readers, changed data, failed commits, and the newest retained checkpoints are never deleted.",
            warning="Local deletion is irreversible; keep this disabled unless remote artifact recovery has been tested.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=9,
            documentation="OPTIONS.md#--wandb_artifact_delete_local_after_upload",
        ),
        ConfigField(
            name="wandb_artifact_minimum_local_checkpoints",
            arg_name="--wandb_artifact_minimum_local_checkpoints",
            ui_label="Minimum Local W&B Checkpoints",
            field_type=FieldType.NUMBER,
            tab="publishing",
            section="wandb_artifacts",
            default_value=1,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Must be non-negative")],
            dependencies=retirement_dependency,
            help_text="Minimum number of newest completed checkpoints that must remain local.",
            tooltip="Set to at least 1 to preserve the newest local recovery point.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=10,
            documentation="OPTIONS.md#--wandb_artifact_minimum_local_checkpoints",
        ),
    )
    for field in wandb_fields:
        registry._add_field(field)

    # Checkpoint Step Interval
    registry._add_field(
        ConfigField(
            name="checkpoint_step_interval",
            arg_name="--checkpoint_step_interval",
            aliases=["--checkpointing_steps"],
            ui_label="Checkpoint Every N Steps",
            field_type=FieldType.NUMBER,
            tab="training",
            section="checkpointing",
            default_value=500,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must be at least 1")],
            help_text="Save model checkpoint every N steps",
            tooltip="Regular checkpoints let you resume training and test different training stages",
            importance=ImportanceLevel.IMPORTANT,
            order=1,
            documentation="OPTIONS.md#--checkpoint_step_interval",
        )
    )

    # Checkpoint Epoch Interval
    registry._add_field(
        ConfigField(
            name="checkpoint_epoch_interval",
            arg_name="--checkpoint_epoch_interval",
            ui_label="Checkpoint Every N Epochs",
            field_type=FieldType.NUMBER,
            tab="training",
            section="checkpointing",
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must be at least 1")],
            help_text="Save a checkpoint after every N completed epochs (leave blank to disable)",
            tooltip="Combine with step interval for fine-grained and end-of-epoch checkpointing.",
            importance=ImportanceLevel.ADVANCED,
            order=2,
            documentation="OPTIONS.md#--checkpoint_epoch_interval",
        )
    )

    # Checkpointing Rolling Steps
    registry._add_field(
        ConfigField(
            name="checkpointing_rolling_steps",
            arg_name="--checkpointing_rolling_steps",
            ui_label="Rolling Checkpoint Window",
            field_type=FieldType.NUMBER,
            tab="training",
            section="checkpointing",
            subsection="advanced",
            default_value=0,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must be at least 1")],
            help_text="Rolling checkpoint window size for continuous checkpointing",
            tooltip="When set, maintains a rolling window of recent checkpoints instead of individual files. Higher values keep more history.",
            importance=ImportanceLevel.ADVANCED,
            order=3,
        )
    )

    # Checkpointing Use Tempdir
    registry._add_field(
        ConfigField(
            name="checkpointing_use_tempdir",
            arg_name="--checkpointing_use_tempdir",
            ui_label="Use Temporary Directory for Checkpoints",
            field_type=FieldType.CHECKBOX,
            tab="training",
            section="checkpointing",
            subsection="advanced",
            default_value=False,
            help_text="Use temporary directory for checkpoint files before final save",
            tooltip="Reduces I/O overhead during checkpointing by writing to temp dir first, then moving to final location.",
            importance=ImportanceLevel.ADVANCED,
            order=4,
        )
    )

    registry._add_field(
        ConfigField(
            name="delete_invalid_checkpoints",
            arg_name="--delete_invalid_checkpoints",
            ui_label="Delete Invalid Resume Checkpoints",
            field_type=FieldType.CHECKBOX,
            tab="training",
            section="checkpointing",
            subsection="advanced",
            default_value=False,
            help_text="Delete local checkpoints that cannot be loaded while resuming.",
            tooltip="When resuming from latest, invalid checkpoints are removed and the next latest checkpoint is tried.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
            documentation="OPTIONS.md#--delete_invalid_checkpoints",
        )
    )

    # Checkpoints Rolling Total Limit
    registry._add_field(
        ConfigField(
            name="checkpoints_rolling_total_limit",
            arg_name="--checkpoints_rolling_total_limit",
            ui_label="Rolling Checkpoint Limit",
            field_type=FieldType.NUMBER,
            tab="training",
            section="checkpointing",
            subsection="advanced",
            default_value=1,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=1, message="Must be at least 1")],
            help_text="Maximum number of rolling checkpoints to keep",
            tooltip="When using rolling checkpoints, limit the number of checkpoints in the rolling window.",
            importance=ImportanceLevel.ADVANCED,
            order=6,
        )
    )

    # Tracker Run Name
    registry._add_field(
        ConfigField(
            name="tracker_run_name",
            arg_name="--tracker_run_name",
            ui_label="Run Name",
            field_type=FieldType.TEXT,
            tab="basic",
            section="project",
            default_value="simpletuner-testing",
            placeholder="simpletuner-testing",
            help_text="Name for this training run in tracking platforms",
            tooltip="Identifies this specific run in WandB/TensorBoard. If not set, uses a generated name.",
            importance=ImportanceLevel.ESSENTIAL,
            order=2,
        )
    )

    # Merge environment configuration toggle
    registry._add_field(
        ConfigField(
            name="merge_environment_config",
            arg_name="merge_environment_config",
            ui_label="Merge active environment defaults",
            field_type=FieldType.CHECKBOX,
            tab="basic",
            section="project",
            subsection="advanced",
            default_value=None,
            help_text="When enabled, values from the Default configuration fill in any unset training options.",
            tooltip="Disable this if you want to have a standalone configuration instead of inheriting the Default configuration.",
            importance=ImportanceLevel.ESSENTIAL,
            order=0,
            custom_component="merge_environment_toggle",
            checkbox_label="Use environment defaults",
            webui_onboarding=True,
        )
    )

    # Tracker Project Name
    registry._add_field(
        ConfigField(
            name="tracker_project_name",
            arg_name="--tracker_project_name",
            ui_label="Project Name",
            field_type=FieldType.TEXT,
            tab="basic",
            section="project",
            default_value="simpletuner",
            placeholder="simpletuner",
            help_text="Project name in tracking platforms",
            tooltip="Groups related training runs together in WandB/logging platforms",
            importance=ImportanceLevel.ESSENTIAL,
            order=1,
        )
    )

    # Tracker Image Layout
    registry._add_field(
        ConfigField(
            name="tracker_image_layout",
            arg_name="--tracker_image_layout",
            ui_label="Image Layout Style",
            field_type=FieldType.SELECT,
            tab="basic",
            section="project_settings",
            subsection="advanced",
            default_value="gallery",
            choices=[
                {"value": "gallery", "label": "Gallery (with slider)"},
                {"value": "table", "label": "Table (row-wise)"},
            ],
            help_text="How validation images are displayed in trackers",
            tooltip="Gallery mode allows easy historical comparison. Table mode shows all at once.",
            importance=ImportanceLevel.ADVANCED,
            order=4,
            dependencies=[FieldDependency(field="report_to", operator="not_equals", value="none", action="show")],
        )
    )

    # Logging Directory
    registry._add_field(
        ConfigField(
            name="logging_dir",
            arg_name="--logging_dir",
            ui_label="Local Logging Directory",
            field_type=FieldType.TEXT,
            tab="basic",
            section="project_settings",
            subsection="advanced",
            default_value="logs",
            help_text="Directory for TensorBoard logs",
            tooltip="Local directory where training metrics are saved. Used by TensorBoard.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
            dependencies=[
                FieldDependency(
                    field="report_to", operator="in", values=["tensorboard", "all", "custom-tracker"], action="show"
                )
            ],
            documentation="OPTIONS.md#--logging_dir",
        )
    )

    # Enable Watermark
    registry._add_field(
        ConfigField(
            name="enable_watermark",
            arg_name="--enable_watermark",
            ui_label="Enable Watermark",
            field_type=FieldType.CHECKBOX,
            tab="validation",
            section="validation_options",
            default_value=False,
            help_text="Add invisible watermark to generated images",
            tooltip="Experimental feature for tracking model outputs. May affect image quality slightly.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=90,
            subsection="advanced",
        )
    )

    # Framerate
    registry._add_field(
        ConfigField(
            name="framerate",
            arg_name="--framerate",
            ui_label="Video Framerate",
            field_type=FieldType.TEXT,
            tab="model",
            section="model_specific",
            default_value=None,
            help_text="Framerate for video model training",
            tooltip="Frames per second for video generation models. Enter an integer value or leave blank for default.",
            importance=ImportanceLevel.ADVANCED,
            order=12,
        )
    )

    # Seed for Each Device
    registry._add_field(
        ConfigField(
            name="seed_for_each_device",
            arg_name="--seed_for_each_device",
            ui_label="Seed Per Device",
            field_type=FieldType.CHECKBOX,
            tab="basic",
            section="project",
            subsection="advanced",
            default_value=True,
            help_text="Use a unique deterministic seed per GPU instead of sharing one seed across devices.",
            tooltip="Disable only when you intentionally want identical seeds on every device (may cause oversampling).",
            importance=ImportanceLevel.ADVANCED,
            order=10,
        )
    )

    # SNR Weight
    registry._add_field(
        ConfigField(
            name="snr_weight",
            arg_name="--snr_weight",
            ui_label="SNR Weight",
            field_type=FieldType.NUMBER,
            tab="training",
            section="loss_functions",
            subsection="advanced",
            default_value=1.0,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0.0, message="Must be non-negative")],
            dependencies=[FieldDependency(field="i_know_what_i_am_doing", operator="equals", value=True)],
            help_text="Multiplier λ applied to the SNR-weighted loss term (1.0 keeps default strength)",
            tooltip="Scales the SNR-weighted loss by λ: values >1 amplify the penalty, values <1 dampen it.",
            importance=ImportanceLevel.ADVANCED,
            order=28,
        )
    )

    # Webhook Config
    registry._add_field(
        ConfigField(
            name="webhook_config",
            arg_name="--webhook_config",
            ui_label="Webhook Configuration",
            field_type=FieldType.SELECT,
            tab="basic",
            section="project_settings",
            subsection="advanced",
            default_value=None,
            choices=[],
            help_text="Select a saved webhook config (managed in Environments tab)",
            tooltip="Pick which webhook configuration to use. Create or edit webhooks in the Environments tab → Webhook Configs.",
            importance=ImportanceLevel.ADVANCED,
            dynamic_choices=True,
            order=6,
        )
    )

    # Webhook Reporting Interval
    registry._add_field(
        ConfigField(
            name="webhook_reporting_interval",
            arg_name="--webhook_reporting_interval",
            ui_label="Webhook Reporting Interval",
            field_type=FieldType.NUMBER,
            tab="basic",
            section="project_settings",
            subsection="advanced",
            default_value=None,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=30, message="Must be at least 30 seconds")],
            help_text="Interval for webhook reports (seconds)",
            tooltip="How often to send status updates via webhook. Minimum: 30 seconds.",
            importance=ImportanceLevel.ADVANCED,
            webui_only=True,  # WebUI manages webhook reporting internally
            order=7,
        )
    )

    # Distillation Method
    registry._add_field(
        ConfigField(
            name="distillation_method",
            arg_name="--distillation_method",
            ui_label="Distillation Method",
            field_type=FieldType.SELECT,
            tab="model",
            section="distillation",
            default_value=None,
            choices=[
                {"value": None, "label": "None"},
                {"value": "lcm", "label": "LCM"},
                {"value": "dcm", "label": "DCM"},
                {"value": "dmd", "label": "DMD"},
                {"value": "perflow", "label": "PerFlow"},
                {"value": "flow_dpo", "label": "Flow-DPO"},
                {"value": "anyflow", "label": "AnyFlow"},
                {"value": "h3_drift", "label": "H3 Drift"},
            ],
            help_text="Method for model distillation",
            tooltip=(
                "Select the distillation approach to use when converting models "
                "(LCM, DCM, DMD, PerFlow, Flow-DPO, AnyFlow, or H3 Drift). "
                "Distillation cannot be combined with text encoder training."
            ),
            importance=ImportanceLevel.ADVANCED,
            allow_empty=True,
            order=1,
        )
    )

    # Distillation Config
    registry._add_field(
        ConfigField(
            name="distillation_config",
            arg_name="--distillation_config",
            ui_label="Distillation Configuration",
            field_type=FieldType.TEXT,
            tab="model",
            section="distillation",
            default_value=None,
            placeholder="path/to/distillation_config.json",
            help_text="Path to distillation configuration file",
            tooltip="JSON config for distillation parameters and settings.",
            importance=ImportanceLevel.ADVANCED,
            order=2,
        )
    )

    # EMA Validation
    registry._add_field(
        ConfigField(
            name="ema_validation",
            arg_name="--ema_validation",
            ui_label="EMA Validation",
            field_type=FieldType.SELECT,
            tab="validation",
            section="validation_options",
            default_value="comparison",
            choices=[
                {"value": "none", "label": "Disable EMA Validation"},
                {"value": "ema_only", "label": "EMA Only"},
                {"value": "comparison", "label": "Compare EMA & Base"},
            ],
            help_text="Control how EMA weights are used during validation runs.",
            tooltip="Choose whether to validate with base weights, EMA weights, or compare both side-by-side.",
            importance=ImportanceLevel.ADVANCED,
            order=91,
        )
    )

    # Fused QKV Projections (already exists but let's ensure it's correct)
    # This field was already added, so no need to add it again

    # Local Rank
    registry._add_field(
        ConfigField(
            name="local_rank",
            arg_name="--local_rank",
            ui_label="Local Rank",
            field_type=FieldType.NUMBER,
            tab="basic",
            section="project",
            subsection="advanced",
            default_value=-1,
            validation_rules=[ValidationRule(ValidationRuleType.MIN, value=0, message="Must be non-negative")],
            help_text="Local rank for distributed training",
            tooltip="For multi-GPU training, specifies the rank of this process. Usually set automatically.",
            importance=ImportanceLevel.ADVANCED,
            order=11,
        )
    )

    # Offload Parameter Path
    registry._add_field(
        ConfigField(
            name="offload_param_path",
            arg_name="--offload_param_path",
            ui_label="Offload Parameter Path",
            field_type=FieldType.TEXT,
            tab="model",
            section="memory_optimization",
            subsection="advanced",
            default_value=None,
            placeholder="path/to/offload_params",
            help_text="Path to offloaded parameter files (DeepSpeed ZeRO only)",
            tooltip="Only used when DeepSpeed ZeRO offloading is enabled; ignored otherwise.",
            importance=ImportanceLevel.ADVANCED,
            order=13,
            dependencies=[FieldDependency(field="model_type", operator="equals", value="full", action="show")],
        )
    )

    # Offset Noise
    registry._add_field(
        ConfigField(
            name="offset_noise",
            arg_name="--offset_noise",
            ui_label="Offset Noise",
            field_type=FieldType.CHECKBOX,
            tab="training",
            section="noise_settings",
            default_value=False,
            help_text="Alternative to zero-SNR for producing dark outputs. Adds a small constant to noise so the model learns to generate very dark or very light images. Only for epsilon/V-prediction models (not flow-matching). Use sparingly; high values can harm training.",
            tooltip="Cross Labs technique for improving contrast range. Requires --noise_offset for magnitude. Not applicable to flow-matching models like Flux.",
            importance=ImportanceLevel.ADVANCED,
            order=5,
        )
    )

    # Quantize Activations
    registry._add_field(
        ConfigField(
            name="quantize_activations",
            arg_name="--quantize_activations",
            ui_label="Quantize Activations",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="quantization",
            default_value=False,
            help_text="Quantize model activations during training",
            tooltip="Experimental feature that quantizes activations to save memory. May affect training quality.",
            importance=ImportanceLevel.EXPERIMENTAL,
            order=33,
        )
    )

    # Refiner Training
    registry._add_field(
        ConfigField(
            name="refiner_training",
            arg_name="--refiner_training",
            ui_label="Refiner Training",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="model_specific",
            default_value=False,
            help_text="Enable refiner model training mode",
            tooltip="When enabled, trains the refiner component of SDXL models for higher quality outputs.",
            importance=ImportanceLevel.ADVANCED,
            order=29,
            documentation="OPTIONS.md#--refiner_training",
        )
    )

    registry._add_field(
        ConfigField(
            name="refiner_training_invert_schedule",
            arg_name="--refiner_training_invert_schedule",
            ui_label="Invert Refiner Schedule",
            field_type=FieldType.CHECKBOX,
            tab="model",
            section="model_specific",
            default_value=False,
            dependencies=[FieldDependency(field="refiner_training", operator="equals", value=True, action="show")],
            help_text="Invert the noise schedule for refiner training",
            tooltip="When enabled, inverts the timestep schedule for refiner training.",
            importance=ImportanceLevel.ADVANCED,
            order=30,
        )
    )

    registry._add_field(
        ConfigField(
            name="refiner_training_strength",
            arg_name="--refiner_training_strength",
            ui_label="Refiner Training Strength",
            field_type=FieldType.NUMBER,
            tab="model",
            section="model_specific",
            default_value=0.2,
            validation_rules=[
                ValidationRule(ValidationRuleType.MIN, value=0.0, message="Must be non-negative"),
                ValidationRule(ValidationRuleType.MAX, value=1.0, message="Must be <= 1.0"),
            ],
            dependencies=[FieldDependency(field="refiner_training", operator="equals", value=True, action="show")],
            help_text="Strength of refiner training",
            tooltip="Controls how much the refiner affects the final output. Higher = stronger effect.",
            importance=ImportanceLevel.ADVANCED,
            order=31,
        )
    )
