"""Desktop app that estimates a brain hemorrhage patient's outcome and checks a CT slice for bleeding.

From the project root:
    python -m ml.outcome.train    (once, to train and save the outcome model)
    python -m ml.vision.train     (once, to train and save the CT model)
    python -m ui.main
"""

import math
import tkinter as tk
from datetime import date
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

from data.cleaning.process import OUTCOME_CODES
from ml.outcome.features import HEMORRHAGE_TYPES
from ml.outcome.ich_score import MAX_GCS, MIN_GCS, ich_score
from ml.outcome.predict import FATAL, explain_fatal_risk, load_model, predict_outcomes
from ml.vision.predict import check_scan, overlay_image
from ml.vision.predict import load_model as load_vision_model

# Best to worst, the same order as OUTCOME_CODES in data/cleaning/process.py.
OUTCOMES = list(OUTCOME_CODES)
ICH_TYPE = "Intracerebral Hemorrhage (ICH)"
MIN_AGE, MAX_AGE = 0, 120
CT_PREVIEW_SIZE = 220
CT_FILE_TYPES = [("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")]

BACKGROUND = "#f4f6f8"
CARD = "#ffffff"
BORDER = "#d8dee4"
TEXT = "#1f2328"
MUTED = "#59636e"
ACCENT = "#1f6feb"
ACCENT_DARK = "#1858c4"
ERROR = "#cf222e"
PLACEHOLDER = "#eaeef2"
FONT = "Segoe UI"


class ClassifierApp:
    def __init__(self, root):
        self.root = root
        root.title("Brain Hemorrhage Outcome Classifier")
        root.configure(background=BACKGROUND)
        setup_styles(root)

        try:
            self.model = load_model()
        except FileNotFoundError:
            self.model = None

        try:
            self.vision_model = load_vision_model()
        except FileNotFoundError:
            self.vision_model = None

        # New patients are scored as this year, capped at the latest year the model learned from.
        self.year = date.today().year
        if self.model is not None:
            latest_year = self.model["year_range"][1]
            if self.year > latest_year:
                self.year = latest_year

        # Form values
        self.age = tk.StringVar()
        self.hemorrhage_type = tk.StringVar()
        self.gcs = tk.StringVar()
        self.volume = tk.StringVar()
        self.intraventricular = tk.BooleanVar()
        self.infratentorial = tk.BooleanVar()

        self.build_header()
        body = ttk.Frame(root, style="App.TFrame", padding=(20, 0, 20, 20))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=3)
        body.columnconfigure(1, weight=2)
        body.columnconfigure(2, weight=2)
        body.rowconfigure(0, weight=1)
        self.build_form(body).grid(row=0, column=0, sticky="nsew", padx=(0, 16))
        self.build_result_panel(body).grid(row=0, column=1, sticky="nsew", padx=(0, 16))
        self.build_ct_panel(body).grid(row=0, column=2, sticky="nsew")

        self.show_empty_result()
        self.show_ct_empty()
        root.bind("<Return>", lambda event: self.classify())

        # Open at the size the contents need, and don't allow shrinking below it.
        root.update_idletasks()
        root.minsize(root.winfo_reqwidth(), root.winfo_reqheight())

    # ---------- Layout ----------

    def build_header(self):
        header = ttk.Frame(self.root, style="App.TFrame", padding=(20, 18, 20, 14))
        header.pack(fill="x")
        ttk.Label(header, text="Brain Hemorrhage Outcome Classifier", style="Title.TLabel").pack(anchor="w")

        sentences = []
        if self.model is None:
            sentences.append("The outcome model isn't trained yet. From the project root, run: python -m ml.outcome.train")
        else:
            auc = self.model["scores"]["AUC for death"]
            sentences.append(
                f"{self.model['description']}, trained on {self.model['patients']:,} patient records "
                f"(AUC for death on held-out patients: {auc:.2f})."
            )
        if self.vision_model is None:
            sentences.append("The CT model isn't trained yet. From the project root, run: python -m ml.vision.train")
        sentences.append("For learning only, not for clinical decisions.")
        ttk.Label(header, text=" ".join(sentences), style="Subtitle.TLabel", wraplength=1000, justify="left").pack(
            anchor="w", pady=(4, 0)
        )

    def build_form(self, parent):
        card = make_card(parent)
        form = ttk.Frame(card, style="Card.TFrame", padding=20)
        form.pack(fill="both", expand=True)

        add_section_title(form, "Patient")
        fields = ttk.Frame(form, style="Card.TFrame")
        fields.pack(fill="x")
        fields.columnconfigure(0, weight=1, uniform="field")
        fields.columnconfigure(1, weight=1, uniform="field")
        add_field(fields, 0, 0, "Age (years)", ttk.Entry(fields, textvariable=self.age))
        add_field(fields, 0, 1, "Year (set automatically)", ttk.Label(fields, text=str(self.year), style="Card.TLabel"))

        add_section_title(form, "Hemorrhage type")
        ttk.Combobox(
            form, textvariable=self.hemorrhage_type, values=list(HEMORRHAGE_TYPES), state="readonly"
        ).pack(fill="x", pady=(0, 10))

        add_section_title(form, "ICH score", hint="Optional. Intracerebral hemorrhage only.")
        ich_fields = ttk.Frame(form, style="Card.TFrame")
        ich_fields.pack(fill="x")
        ich_fields.columnconfigure(0, weight=1, uniform="field")
        ich_fields.columnconfigure(1, weight=1, uniform="field")
        gcs_box = ttk.Spinbox(ich_fields, textvariable=self.gcs, from_=MIN_GCS, to=MAX_GCS)
        add_field(ich_fields, 0, 0, f"Glasgow Coma Scale ({MIN_GCS}-{MAX_GCS})", gcs_box)
        volume_entry = ttk.Entry(ich_fields, textvariable=self.volume)
        add_field(ich_fields, 0, 1, "Bleed volume on CT (mL)", volume_entry)
        ventricles_check = ttk.Checkbutton(
            form, text="Blood has spread into the ventricles", variable=self.intraventricular,
            style="Card.TCheckbutton",
        )
        ventricles_check.pack(anchor="w", pady=2)
        location_check = ttk.Checkbutton(
            form, text="Bleed started in the brainstem or cerebellum", variable=self.infratentorial,
            style="Card.TCheckbutton",
        )
        location_check.pack(anchor="w", pady=(2, 10))

        # The ICH score inputs only switch on when the hemorrhage type is ICH.
        self.ich_widgets = [gcs_box, volume_entry, ventricles_check, location_check]
        self.hemorrhage_type.trace_add("write", self.update_ich_fields)
        self.update_ich_fields()

        buttons = ttk.Frame(form, style="Card.TFrame")
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Classify", style="Primary.TButton", command=self.classify).pack(side="right")
        ttk.Button(buttons, text="Clear", style="Secondary.TButton", command=self.clear_form).pack(
            side="right", padx=(0, 8)
        )
        return card

    def build_result_panel(self, parent):
        card = make_card(parent)
        panel = ttk.Frame(card, style="Card.TFrame", padding=20)
        panel.pack(fill="both", expand=True)

        # Wrap widths are kept under the width of the probability rows,
        # so long text wraps instead of making the window wider.
        ttk.Label(panel, text="Risk of death", style="Section.TLabel").pack(anchor="w")
        self.result_label = ttk.Label(panel, text="", style="Result.TLabel", wraplength=300)
        self.result_label.pack(anchor="w", pady=(6, 2))
        self.result_note = ttk.Label(panel, text="", style="Hint.TLabel", wraplength=300, justify="left")
        self.result_note.pack(anchor="w")

        ttk.Separator(panel).pack(fill="x", pady=14)
        ttk.Label(panel, text="Probability by outcome", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

        rows = ttk.Frame(panel, style="Card.TFrame")
        rows.pack(fill="x")
        rows.columnconfigure(1, weight=1)
        self.bars = {}
        self.percent_labels = {}
        for row, outcome in enumerate(OUTCOMES):
            ttk.Label(rows, text=outcome, style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=4)
            bar = ttk.Progressbar(rows, style="Outcome.Horizontal.TProgressbar", maximum=100, length=120)
            bar.grid(row=row, column=1, sticky="ew", padx=10)
            percent = ttk.Label(rows, text="", style="Hint.TLabel", width=5, anchor="e")
            percent.grid(row=row, column=2, sticky="e")
            self.bars[outcome] = bar
            self.percent_labels[outcome] = percent

        ttk.Separator(panel).pack(fill="x", pady=14)
        ttk.Label(panel, text="What moved the risk", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            panel, text="Change in risk of death, in percentage points, vs. a typical patient.",
            style="Hint.TLabel", wraplength=300, justify="left",
        ).pack(anchor="w", pady=(2, 6))
        self.changes_frame = ttk.Frame(panel, style="Card.TFrame")
        self.changes_frame.pack(fill="x")
        self.changes_frame.columnconfigure(1, weight=1)

        ttk.Separator(panel).pack(fill="x", pady=14)
        ttk.Label(panel, text="ICH score", style="Section.TLabel").pack(anchor="w")
        self.ich_label = ttk.Label(panel, text="", style="Score.TLabel", wraplength=300)
        self.ich_label.pack(anchor="w", pady=(6, 2))
        self.ich_note = ttk.Label(panel, text="", style="Hint.TLabel", wraplength=300, justify="left")
        self.ich_note.pack(anchor="w")
        return card

    def build_ct_panel(self, parent):
        card = make_card(parent)
        panel = ttk.Frame(card, style="Card.TFrame", padding=20)
        panel.pack(fill="both", expand=True)

        ttk.Label(panel, text="CT scan check", style="Section.TLabel").pack(anchor="w")
        ttk.Label(
            panel, text="Optional. Does one axial head CT slice show a hemorrhage? A separate model from the outcome estimate.",
            style="Hint.TLabel", wraplength=CT_PREVIEW_SIZE, justify="left",
        ).pack(anchor="w", pady=(2, 10))

        self.ct_button = ttk.Button(
            panel, text="Choose CT image…", style="Secondary.TButton", command=self.choose_ct_image
        )
        self.ct_button.pack(anchor="w", pady=(0, 12))
        if self.vision_model is None:
            self.ct_button.state(["disabled"])

        # A plain gray square until an image is chosen, so the panel keeps its size.
        self.ct_placeholder = ImageTk.PhotoImage(Image.new("RGB", (CT_PREVIEW_SIZE, CT_PREVIEW_SIZE), PLACEHOLDER))
        self.ct_photo = None
        self.ct_preview = tk.Label(panel, image=self.ct_placeholder, background=CARD, borderwidth=0)
        self.ct_preview.pack(anchor="w")

        self.ct_result = ttk.Label(panel, text="", style="Score.TLabel", wraplength=CT_PREVIEW_SIZE)
        self.ct_result.pack(anchor="w", pady=(12, 2))
        self.ct_note = ttk.Label(panel, text="", style="Hint.TLabel", wraplength=CT_PREVIEW_SIZE, justify="left")
        self.ct_note.pack(anchor="w")
        return card

    def update_ich_fields(self, *args):
        """Switch the ICH score inputs on for intracerebral hemorrhage and off for every other type."""
        if self.hemorrhage_type.get() == ICH_TYPE:
            state = ["!disabled"]
        else:
            state = ["disabled"]
        for widget in self.ich_widgets:
            widget.state(state)

    # ---------- Actions ----------

    def classify(self):
        patient, ich_inputs, errors = self.read_form()
        if errors:
            self.show_form_errors(errors)
            return

        if self.model is None:
            self.show_not_trained()
        else:
            outcomes = predict_outcomes(self.model, patient)
            changes = explain_fatal_risk(self.model, patient)
            self.show_prediction(patient, outcomes, changes)

        ich = None
        if ich_inputs is not None:
            ich = ich_score(
                gcs=ich_inputs["gcs"],
                volume_ml=ich_inputs["volume_ml"],
                intraventricular=ich_inputs["intraventricular"],
                infratentorial=ich_inputs["infratentorial"],
                age=patient["age"],
            )
        self.show_ich_score(patient, ich)

    def clear_form(self):
        self.age.set("")
        self.hemorrhage_type.set("")
        self.gcs.set("")
        self.volume.set("")
        self.intraventricular.set(False)
        self.infratentorial.set(False)
        self.show_empty_result()
        self.show_ct_empty()

    def choose_ct_image(self):
        path = filedialog.askopenfilename(title="Choose one axial head CT slice", filetypes=CT_FILE_TYPES)
        if not path:
            return

        try:
            result = check_scan(self.vision_model, path)
        except (ValueError, OSError, Image.DecompressionBombError) as error:
            # ValueError: no head or brain found. OSError: not an image file or can't be read.
            self.show_ct_error(str(error))
            return
        self.show_ct_result(result)

    def read_form(self):
        """Check the form and return (patient, ich_inputs, errors).

        patient is None if anything is wrong. ich_inputs is None unless the
        hemorrhage is intracerebral and the GCS and volume are filled in.
        """
        errors = []

        age = None
        age_text = self.age.get().strip()
        if not age_text.isdigit():
            errors.append("Age must be a whole number.")
        else:
            age = int(age_text)
            if age < MIN_AGE or age > MAX_AGE:
                errors.append(f"Age must be between {MIN_AGE} and {MAX_AGE}.")

        hemorrhage_type = self.hemorrhage_type.get()
        if not hemorrhage_type:
            errors.append("Choose a hemorrhage type.")

        ich_inputs = None
        if hemorrhage_type == ICH_TYPE:
            ich_inputs, ich_errors = self.read_ich_fields()
            errors.extend(ich_errors)

        if errors:
            return None, None, errors

        patient = {
            "age": age,
            "hemorrhage_type": hemorrhage_type,
            "year": self.year,
        }
        return patient, ich_inputs, []

    def read_ich_fields(self):
        """Return (ich_inputs, errors). ich_inputs is None if GCS and volume are both blank."""
        gcs_text = self.gcs.get().strip()
        volume_text = self.volume.get().strip()
        if not gcs_text and not volume_text:
            return None, []
        if not gcs_text or not volume_text:
            return None, ["For the ICH score, enter both GCS and bleed volume, or leave both blank."]

        errors = []

        gcs = None
        if not gcs_text.isdigit():
            errors.append(f"GCS must be a whole number from {MIN_GCS} to {MAX_GCS}.")
        else:
            gcs = int(gcs_text)
            if gcs < MIN_GCS or gcs > MAX_GCS:
                errors.append(f"GCS must be a whole number from {MIN_GCS} to {MAX_GCS}.")

        volume = None
        try:
            volume = float(volume_text)
        except ValueError:
            errors.append("Bleed volume must be a number of mL, e.g. 25.")
        else:
            if not math.isfinite(volume) or volume < 0:
                errors.append("Bleed volume must be 0 mL or more.")

        if errors:
            return None, errors

        ich_inputs = {
            "gcs": gcs,
            "volume_ml": volume,
            "intraventricular": self.intraventricular.get(),
            "infratentorial": self.infratentorial.get(),
        }
        return ich_inputs, []

    # ---------- Result panel states ----------

    def show_empty_result(self):
        self.result_label.configure(text="—", style="ResultMuted.TLabel")
        self.result_note.configure(text="Fill in the form and press Classify.", style="Hint.TLabel")
        self.reset_bars()
        self.show_changes(None)
        self.reset_ich_score()

    def show_form_errors(self, errors):
        lines = []
        for error in errors:
            lines.append(f"•  {error}")
        self.result_label.configure(text="Check the form", style="ResultError.TLabel")
        self.result_note.configure(text="\n".join(lines), style="Card.TLabel")
        self.reset_bars()
        self.show_changes(None)
        self.reset_ich_score()

    def show_not_trained(self):
        self.result_label.configure(text="Not available", style="ResultMuted.TLabel")
        self.result_note.configure(
            text="The model isn't trained yet. From the project root, run\n"
            "python -m ml.outcome.train\nthen restart the app.",
            style="Hint.TLabel",
        )
        self.reset_bars()
        self.show_changes(None)

    def show_prediction(self, patient, outcomes, changes):
        risk = outcomes[FATAL]
        average = self.model["average_rates"][FATAL]
        self.result_label.configure(text=f"{risk:.0%}", style="Result.TLabel")

        note = f"{risk / average:.1f} times the average patient's risk ({average:.0%})."
        youngest, oldest = self.model["age_range"]
        if patient["age"] < youngest or patient["age"] > oldest:
            note += (
                f"\nThe model learned from ages {youngest}-{oldest}, "
                f"so this estimate for age {patient['age']} is less reliable."
            )
        self.result_note.configure(text=note, style="Hint.TLabel")

        for outcome in OUTCOMES:
            probability = outcomes[outcome]
            self.bars[outcome]["value"] = probability * 100
            self.percent_labels[outcome].configure(text=f"{probability:.0%}")

        self.show_changes(changes)

    def reset_bars(self):
        for outcome in OUTCOMES:
            self.bars[outcome]["value"] = 0
            self.percent_labels[outcome].configure(text="—")

    def show_changes(self, changes):
        for child in self.changes_frame.winfo_children():
            child.destroy()

        if changes is None:
            ttk.Label(self.changes_frame, text="No patient classified yet.", style="Hint.TLabel").grid(
                row=0, column=0, sticky="w"
            )
            return

        for index, change in enumerate(changes):
            row = index * 2
            points = change["change"] * 100
            if abs(points) < 0.5:
                points_text = "±0 points"
            else:
                points_text = f"{points:+.0f} points"

            ttk.Label(self.changes_frame, text=change["input"], style="Card.TLabel").grid(
                row=row, column=0, sticky="w", pady=(4, 0)
            )
            ttk.Label(self.changes_frame, text=points_text, style="Card.TLabel").grid(
                row=row, column=1, sticky="e", pady=(4, 0)
            )
            ttk.Label(
                self.changes_frame, text=change["detail"], style="Hint.TLabel", wraplength=300, justify="left"
            ).grid(row=row + 1, column=0, columnspan=2, sticky="w")

    def show_ich_score(self, patient, ich):
        if patient["hemorrhage_type"] != ICH_TYPE:
            self.ich_label.configure(text="Not applicable", style="ScoreMuted.TLabel")
            self.ich_note.configure(text="The ICH score is for intracerebral hemorrhage only.")
            return

        if ich is None:
            self.ich_label.configure(text="Not calculated", style="ScoreMuted.TLabel")
            self.ich_note.configure(text="Enter GCS and bleed volume in the form to calculate it.")
            return

        self.ich_label.configure(
            text=f"{ich['score']} of 6: {ich['mortality']:.0%} 30-day mortality", style="Score.TLabel"
        )
        lines = []
        for reason, points in ich["points"]:
            lines.append(f"+{points}   {reason}")
        lines.append("")
        lines.append("A published clinical score (Hemphill et al., Stroke 2001), not learned from this app's data.")
        self.ich_note.configure(text="\n".join(lines))

    def reset_ich_score(self):
        self.ich_label.configure(text="—", style="ScoreMuted.TLabel")
        self.ich_note.configure(text="")

    # ---------- CT panel states ----------

    def show_ct_empty(self):
        self.ct_photo = None
        self.ct_preview.configure(image=self.ct_placeholder)
        if self.vision_model is None:
            self.ct_result.configure(text="Not available", style="ScoreMuted.TLabel")
            self.ct_note.configure(
                text="The CT model isn't trained yet. From the project root, run\n"
                "python -m ml.vision.train\nthen restart the app."
            )
            return
        self.ct_result.configure(text="—", style="ScoreMuted.TLabel")
        self.ct_note.configure(text="Choose a PNG or JPG of one axial head CT slice, shown in a brain window.")

    def show_ct_error(self, message):
        self.ct_photo = None
        self.ct_preview.configure(image=self.ct_placeholder)
        self.ct_result.configure(text="Couldn't check this image", style="ScoreError.TLabel")
        self.ct_note.configure(text=message)

    def show_ct_result(self, result):
        probability = result["probability"]
        preview = overlay_image(result["scan"]).resize((CT_PREVIEW_SIZE, CT_PREVIEW_SIZE), Image.Resampling.BILINEAR)
        # Tk only shows the image while Python keeps a reference to it.
        self.ct_photo = ImageTk.PhotoImage(preview)
        self.ct_preview.configure(image=self.ct_photo)

        if probability >= 0.5:
            headline = "Hemorrhage likely"
        else:
            headline = "No hemorrhage found"
        self.ct_result.configure(text=f"{headline} ({probability:.0%})", style="Score.TLabel")

        lines = [
            f"{probability:.0%} chance this slice shows a hemorrhage.",
            f"Bright, blood-like area: {result['bright_share']:.1%} of the brain on this slice (an area, not a volume).",
            "Blue line: the brain found inside the skull. Orange: the bright areas measured.",
        ]
        if probability < 0.5:
            lines.append("The outcome estimate assumes a confirmed hemorrhage.")
        auc = self.vision_model["test_scores"]["AUC"]
        lines.append("")
        lines.append(
            f"{self.vision_model['model_name']}, trained on {self.vision_model['images']} images "
            f"(test AUC {auc:.2f} on {self.vision_model['test_images']}). One slice can miss a small bleed."
        )
        self.ct_note.configure(text="\n".join(lines))


# ---------- Small layout helpers ----------


def make_card(parent):
    """A white panel with a thin grey border."""
    return tk.Frame(parent, background=CARD, highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER)


def add_section_title(parent, title, hint=None):
    heading = ttk.Frame(parent, style="Card.TFrame")
    heading.pack(fill="x", pady=(4, 6))
    ttk.Label(heading, text=title, style="Section.TLabel").pack(side="left")
    if hint:
        ttk.Label(heading, text=hint, style="Hint.TLabel").pack(side="left", padx=(10, 0))


def add_field(parent, row, column, label, widget):
    """Put a small label with its input underneath into a two-column grid."""
    if column == 0:
        padx = (0, 8)
    else:
        padx = (8, 0)
    ttk.Label(parent, text=label, style="Field.TLabel").grid(row=row * 2, column=column, sticky="w", padx=padx)
    widget.grid(row=row * 2 + 1, column=column, sticky="ew", padx=padx, pady=(2, 10))


def setup_styles(root):
    style = ttk.Style(root)
    # "clam" lets us set colors on every widget; the native Windows theme ignores most of them.
    style.theme_use("clam")
    root.option_add("*TCombobox*Listbox.font", (FONT, 10))

    style.configure(".", font=(FONT, 10), background=BACKGROUND, foreground=TEXT)
    style.configure("App.TFrame", background=BACKGROUND)
    style.configure("Card.TFrame", background=CARD)

    style.configure("Title.TLabel", background=BACKGROUND, font=(FONT, 18, "bold"))
    style.configure("Subtitle.TLabel", background=BACKGROUND, foreground=MUTED)
    style.configure("Card.TLabel", background=CARD)
    style.configure("Section.TLabel", background=CARD, font=(FONT, 11, "bold"))
    style.configure("Field.TLabel", background=CARD, foreground=MUTED, font=(FONT, 9))
    style.configure("Hint.TLabel", background=CARD, foreground=MUTED, font=(FONT, 9))
    style.configure("Result.TLabel", background=CARD, foreground=TEXT, font=(FONT, 20, "bold"))
    style.configure("ResultMuted.TLabel", background=CARD, foreground=MUTED, font=(FONT, 20, "bold"))
    style.configure("ResultError.TLabel", background=CARD, foreground=ERROR, font=(FONT, 20, "bold"))
    style.configure("Score.TLabel", background=CARD, foreground=TEXT, font=(FONT, 13, "bold"))
    style.configure("ScoreMuted.TLabel", background=CARD, foreground=MUTED, font=(FONT, 13, "bold"))
    style.configure("ScoreError.TLabel", background=CARD, foreground=ERROR, font=(FONT, 13, "bold"))

    style.configure("Card.TCheckbutton", background=CARD)
    style.map("Card.TCheckbutton", background=[("active", CARD)], foreground=[("disabled", MUTED)])

    style.configure("TEntry", padding=6, fieldbackground=CARD, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER)
    style.map(
        "TEntry",
        bordercolor=[("focus", ACCENT)],
        lightcolor=[("focus", ACCENT)],
        fieldbackground=[("disabled", BACKGROUND)],
    )
    style.configure(
        "TCombobox", padding=5, fieldbackground=CARD, background=CARD,
        bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED,
    )
    # Without this, a read-only combobox shows its chosen value highlighted in blue.
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", CARD)],
        selectbackground=[("readonly", CARD)],
        selectforeground=[("readonly", TEXT)],
        bordercolor=[("focus", ACCENT)],
    )
    style.configure(
        "TSpinbox", padding=5, fieldbackground=CARD, background=CARD,
        bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, arrowcolor=MUTED,
    )
    style.map(
        "TSpinbox",
        bordercolor=[("focus", ACCENT)],
        lightcolor=[("focus", ACCENT)],
        fieldbackground=[("disabled", BACKGROUND)],
    )

    style.configure(
        "Primary.TButton", background=ACCENT, foreground="white", font=(FONT, 10, "bold"),
        padding=(20, 8), borderwidth=0, focuscolor=ACCENT,
    )
    style.map("Primary.TButton", background=[("pressed", ACCENT_DARK), ("active", ACCENT_DARK)])
    style.configure(
        "Secondary.TButton", background=CARD, foreground=TEXT, padding=(20, 8),
        bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD, focuscolor=CARD,
    )
    style.map("Secondary.TButton", background=[("pressed", BACKGROUND), ("active", BACKGROUND)])

    style.configure(
        "Outcome.Horizontal.TProgressbar", thickness=10, troughcolor="#eaeef2", background=ACCENT,
        bordercolor="#eaeef2", lightcolor=ACCENT, darkcolor=ACCENT,
    )


def enable_sharp_text_on_windows():
    """Without this, Windows stretches the window on high-resolution screens and the text looks blurry."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except (ImportError, AttributeError, OSError):
        pass


def main():
    enable_sharp_text_on_windows()
    root = tk.Tk()
    ClassifierApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
