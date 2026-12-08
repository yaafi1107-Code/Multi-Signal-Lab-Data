use eframe::egui::{self, Color32, RichText};
use egui_plot::{Line, Plot, PlotPoints};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Write},
    process::{Command, Stdio},
    sync::mpsc::{self, Receiver, Sender},
};
const DATA: [&str; 8] = [
    "beef",
    "pork",
    "nh3_h2",
    "explosives",
    "polymer",
    "staircase",
    "calibration",
    "fruit",
];
const PAGES: [&str; 14] = [
    "Overview",
    "Dataset Explorer",
    "Data Quality",
    "Signal Operations",
    "Convolution Lab",
    "Digital Filter Lab",
    "Frequency Analysis",
    "Feature Analysis",
    "PCA Visualization",
    "Dataset-Specific",
    "Drift Compensation",
    "Classification & Reg.",
    "Validation Center",
    "Export Results",
];
const FILTERS: [&str; 13] = [
    "moving_average",
    "gaussian",
    "savgol",
    "median",
    "hampel",
    "trimmed_mean",
    "detrend",
    "fir_lowpass",
    "fir_highpass",
    "fir_bandpass",
    "butterworth_lp",
    "butterworth_hp",
    "butterworth_bp",
];
struct App {
    tx: Option<Sender<Value>>,
    rx: Option<Receiver<Value>>,
    dataset: usize,
    page: usize,
    records: Vec<String>,
    record: usize,
    channel: usize,
    generation: u64,
    request: u64,
    latest: u64,
    result: Value,
    export_result: Value,
    ml_result: Value,
    specific_result: Value,
    pca_result: Value,
    feature_result: Value,
    stft_result: Value,
    stft_n: usize,
    stft_overlap: usize,
    conv_result: Value,
    conv_kernel: String,
    conv_mode: usize,
    conv_boundary: usize,
    filter_result: Value,
    compare_result: Value,
    filter_label: String,
    pending_filter_label: String,
    fft_result: Value,
    welch_result: Value,
    status: String,
    filter: usize,
    window: usize,
    cutoff: f64,
    high: f64,
    side: bool,
    inspector: bool,
    started: bool,
    operation: usize,
    channel_b: usize,
    alpha: f64,
}
impl Default for App {
    fn default() -> Self {
        Self {
            tx: None,
            rx: None,
            dataset: 0,
            page: 0,
            records: vec![],
            record: 0,
            channel: 0,
            generation: 0,
            request: 0,
            latest: 0,
            result: Value::Null,
            export_result: Value::Null,
            ml_result: Value::Null,
            specific_result: Value::Null,
            pca_result: Value::Null,
            feature_result: Value::Null,
            stft_result: Value::Null,
            stft_n: 64,
            stft_overlap: 32,
            conv_result: Value::Null,
            conv_kernel: "0.25, 0.5, 0.25".into(),
            conv_mode: 0,
            conv_boundary: 0,
            filter_result: Value::Null,
            compare_result: Value::Null,
            filter_label: String::new(),
            pending_filter_label: String::new(),
            fft_result: Value::Null,
            welch_result: Value::Null,
            status: "Starting backend".into(),
            filter: 0,
            window: 5,
            cutoff: 0.003,
            high: 0.006,
            side: true,
            inspector: true,
            started: false,
            operation: 0,
            channel_b: 0,
            alpha: 0.5,
        }
    }
}
impl App {
    fn start(&mut self, ctx: egui::Context) {
        let (tx, requests) = mpsc::channel::<Value>();
        let (replies, rx) = mpsc::channel::<Value>();
        self.tx = Some(tx);
        self.rx = Some(rx);
        std::thread::spawn(move || {
            let python = std::env::var("MSLAB_PYTHON").unwrap_or_else(|_| "python".into());
            let child = Command::new(python)
                .args(["-u", "-m", "backend.worker"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn();
            let mut child = match child {
                Ok(c) => c,
                Err(e) => {
                    let _ = replies.send(json!({"error":e.to_string()}));
                    ctx.request_repaint();
                    return;
                }
            };
            let mut input = child.stdin.take().unwrap();
            let mut output = BufReader::new(child.stdout.take().unwrap());
            for req in requests {
                let mut line = String::new();
                if writeln!(input, "{req}").is_err()
                    || input.flush().is_err()
                    || output.read_line(&mut line).unwrap_or(0) == 0
                {
                    let _ = replies.send(json!({"error":"Python worker disconnected"}));
                    ctx.request_repaint();
                    break;
                }
                let reply = serde_json::from_str(&line)
                    .unwrap_or_else(|_| json!({"error":"Invalid JSON reply"}));
                if replies.send(reply).is_err() {
                    break;
                }
                ctx.request_repaint();
            }
            let _ = child.kill();
            let _ = child.wait();
        });
        self.send("list", json!({}));
    }
    fn send(&mut self, action: &str, params: Value) {
        if matches!(action, "list" | "load" | "clean") {
            self.fft_result = Value::Null;
            self.welch_result = Value::Null;
        }
        if matches!(action, "list" | "load" | "clean") {
            self.filter_result = Value::Null;
            self.compare_result = Value::Null;
        }
        if matches!(action, "filter" | "export") {
            self.pending_filter_label = format!(
                "{} | window {} | cutoff {} | upper {}",
                FILTERS[self.filter], self.window, self.cutoff, self.high
            );
        }
        if matches!(action, "list" | "load" | "clean") {
            self.conv_result = Value::Null;
        }
        if matches!(action, "list" | "load" | "clean") {
            self.stft_result = Value::Null;
        }
        if matches!(action, "list" | "load" | "clean") {
            self.feature_result = Value::Null;
        }
        if action == "list" {
            self.pca_result = Value::Null;
        }
        if matches!(action, "list" | "load" | "clean") {
            self.specific_result = Value::Null;
        }
        if matches!(action, "list" | "load" | "clean") {
            self.ml_result = Value::Null;
        }
        if matches!(action, "list" | "load" | "clean") {
            self.export_result = Value::Null;
        }
        self.request += 1;
        self.latest = self.request;
        let q = json!({"action":action,"dataset":DATA[self.dataset],"recording":self.records.get(self.record),"channel":self.channel,"dataset_generation":self.generation,"request_id":self.request,"params":params});
        if let Some(tx) = &self.tx {
            self.status = if tx.send(q).is_ok() {
                "Processing".into()
            } else {
                "Backend unavailable".into()
            };
        }
    }
    fn load(&mut self) {
        if !self.records.is_empty() {
            self.send("load", json!({}));
        }
    }
    fn receive(&mut self) {
        let mut messages = vec![];
        if let Some(rx) = &self.rx {
            while let Ok(v) = rx.try_recv() {
                messages.push(v);
            }
        }
        for v in messages {
            if v.get("request_id").is_none() {
                self.status = v["error"].as_str().unwrap_or("Backend error").into();
                continue;
            }
            if v["dataset_generation"].as_u64() != Some(self.generation)
                || v["request_id"].as_u64() != Some(self.latest)
            {
                continue;
            }
            if v["ok"] != true {
                self.status = v["error"].as_str().unwrap_or("Error").into();
                continue;
            }
            self.status = "Backend connected".into();
            if v["result"]["export_snapshot"].is_object() {
                self.export_result = v["result"]["export_snapshot"].clone();
                continue;
            }
            if v["result"]["ml_lab"].is_object() {
                self.ml_result = v["result"]["ml_lab"].clone();
                continue;
            }
            if v["result"]["specific_lab"].is_object() {
                self.specific_result = v["result"]["specific_lab"].clone();
                continue;
            }
            if v["result"]["pca_lab"].is_object() {
                self.pca_result = v["result"]["pca_lab"].clone();
                continue;
            }
            if let Some(a) = v["result"]["recordings"].as_array() {
                self.records = a
                    .iter()
                    .filter_map(|x| x.as_str().map(str::to_owned))
                    .collect();
                self.record = 0;
                self.channel = 0;
                self.load();
            } else {
                let spectrum = &v["result"]["spectrum"];
                if spectrum["amplitude"].is_array() {
                    self.fft_result = spectrum.clone();
                }
                if spectrum["psd"].is_array() {
                    self.welch_result = spectrum.clone();
                }
                let r = &v["result"];
                if r["residual"].is_array() && r["metrics"].is_object() {
                    self.filter_result = r.clone();
                    self.filter_label = self.pending_filter_label.clone();
                }
                if r["recommendation"].is_array() {
                    self.compare_result = r["recommendation"].clone();
                }
                if v["result"]["convolution_lab"].is_object() {
                    self.conv_result = v["result"]["convolution_lab"].clone();
                }
                if v["result"]["stft"]["display_rgb"].is_array() {
                    self.stft_result = v["result"]["stft"].clone();
                }
                if v["result"]["feature_lab"].is_object() {
                    self.feature_result = v["result"]["feature_lab"].clone();
                }
                self.result = v["result"].clone();
            }
        }
    }
    fn operations_view(
        &mut self,
        ui: &mut egui::Ui,
        blue: Color32,
        teal: Color32,
        orange: Color32,
    ) {
        let methods = ["add", "subtract", "multiply", "weighted", "differentiate"];
        ui.label("Python DSP | Cleaned channels from one recording only");
        if matches!(DATA[self.dataset], "explosives" | "fruit") {
            ui.label("This operation is restricted for the selected dataset.");
            return;
        }
        let names: Vec<String> = self.result["channels"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        if names.is_empty() {
            ui.label("Select a recording and wait for loading.");
            return;
        }
        self.channel_b = self.channel_b.min(names.len() - 1);
        ui.label(format!(
            "Channel A: {} (change in Inspector)",
            names
                .get(self.channel)
                .map(String::as_str)
                .unwrap_or("Unknown")
        ));
        egui::ComboBox::from_id_salt("operation_method")
            .selected_text(methods[self.operation])
            .show_ui(ui, |ui| {
                for (i, name) in methods.iter().enumerate() {
                    ui.selectable_value(&mut self.operation, i, *name);
                }
            });
        if self.operation != 4 {
            egui::ComboBox::from_id_salt("operation_b")
                .selected_text(&names[self.channel_b])
                .show_ui(ui, |ui| {
                    for (i, name) in names.iter().enumerate() {
                        ui.selectable_value(&mut self.channel_b, i, name);
                    }
                });
        }
        if self.operation == 3 {
            ui.add(egui::Slider::new(&mut self.alpha, 0.0..=1.0).text("Weight A"));
        }
        ui.label(
            "Numeric operations only; confirm compatible physical units before interpretation.",
        );
        let allowed = self.status != "Processing"
            && self.tx.is_some()
            && (self.operation != 4
                || (self.result["audit"]["regular"] == true
                    && DATA[self.dataset] != "calibration"));
        if ui
            .add_enabled(allowed, egui::Button::new("Run operation"))
            .clicked()
        {
            self.send("operations", json!({"operation": methods[self.operation], "channel_b":self.channel_b,"alpha":self.alpha}));
        }
        ui.heading("Input preview - selected channel");
        let id = format!(
            "ops_input_{}_{}_{}",
            self.dataset, self.record, self.channel
        );
        plot(
            ui,
            &id,
            &self.result["axis"],
            &[
                ("Raw", &self.result["raw"], Color32::GRAY),
                ("Cleaned", &self.result["cleaned"], blue),
            ],
        );
        let r = &self.result["operations"];
        if r.is_object() {
            ui.heading(format!(
                "Last computed operation: {}",
                r["operation"].as_str().unwrap_or("")
            ));
            ui.label(format!(
                "A: {} | B: {} | Weight: {}",
                r["name_a"], r["name_b"], r["alpha"]
            ));
            plot(
                ui,
                "ops_inputs",
                &r["axis"],
                &[("A", &r["input_a"], blue), ("B", &r["input_b"], teal)],
            );
            plot(
                ui,
                "ops_output",
                &r["axis"],
                &[("Output", &r["output"], orange)],
            );
            ui.label(format!("Output units: {}", r["output_unit"]));
            if let Some(metrics) = r["metrics"].as_object() {
                for (k, v) in metrics {
                    ui.label(format!("{k}: {v}"));
                }
            }
        } else {
            ui.label("Run operation to generate output.");
        }
    }
    fn stft_view(&mut self, ui: &mut egui::Ui) {
        ui.separator();
        ui.heading("STFT spectrogram | Hann window");
        let allowed = self.result["capabilities"]["stft"] == true
            && self.result["audit"]["excluded"] == false
            && !matches!(DATA[self.dataset], "fruit" | "staircase" | "explosives");
        let count = self.result["axis"].as_array().map_or(0, Vec::len);
        if !allowed || count < 4 {
            ui.label("STFT unavailable: requires an eligible regular axis and valid signal.");
            return;
        }
        self.stft_n = self.stft_n.clamp(4, count.min(256));
        ui.add(egui::Slider::new(&mut self.stft_n, 4..=count.min(256)).text("Segment samples"));
        self.stft_overlap = self.stft_overlap.min(self.stft_n - 1);
        ui.add(
            egui::Slider::new(&mut self.stft_overlap, 0..=self.stft_n - 1).text("Overlap samples"),
        );
        if ui
            .add_enabled(
                self.status != "Processing" && self.tx.is_some(),
                egui::Button::new("Run STFT"),
            )
            .clicked()
        {
            self.send(
                "stft",
                json!({"lab":true,"nperseg":self.stft_n,"noverlap":self.stft_overlap}),
            );
        }
        let r = &self.stft_result;
        if let (Some(rows), Some(t), Some(f)) = (
            r["display_rgb"].as_array(),
            r["display_t"].as_array(),
            r["f"].as_array(),
        ) {
            if rows.is_empty() || t.is_empty() || f.is_empty() {
                return;
            }
            ui.label(format!(
                "Last result: segment {} | overlap {} | relative power -80 to 0 dB",
                r["nperseg"], r["noverlap"]
            ));
            let (rect, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width().max(80.0), 250.0),
                egui::Sense::hover(),
            );
            let painter = ui.painter_at(rect);
            let dx = rect.width() / t.len() as f32;
            let dy = rect.height() / rows.len() as f32;
            for (i, row) in rows.iter().enumerate() {
                if let Some(cells) = row.as_array() {
                    for (j, cell) in cells.iter().enumerate() {
                        if let Some(rgb) = cell.as_array() {
                            if rgb.len() == 3 {
                                let c = Color32::from_rgb(
                                    rgb[0].as_u64().unwrap_or(0) as u8,
                                    rgb[1].as_u64().unwrap_or(0) as u8,
                                    rgb[2].as_u64().unwrap_or(0) as u8,
                                );
                                let p = egui::pos2(
                                    rect.left() + j as f32 * dx,
                                    rect.bottom() - (i + 1) as f32 * dy,
                                );
                                painter.rect_filled(
                                    egui::Rect::from_min_size(p, egui::vec2(dx, dy)),
                                    0.0,
                                    c,
                                );
                            }
                        }
                    }
                }
            }
            ui.label(format!(
                "Horizontal: elapsed {} | {} to {}",
                r["axis_unit"],
                r["t"][0],
                r["t"][r["t"].as_array().map_or(1, Vec::len) - 1]
            ));
            ui.label(format!(
                "Vertical: {} to {} {} (bottom to top)",
                f[0],
                f[f.len() - 1],
                r["frequency_unit"]
            ));
            ui.label("Viridis: dark purple = low power, yellow = high power; relative to record maximum.");
            if r["display_pooled"] == true {
                ui.label("Display-only max pooling of adjacent time bins; original STFT retained in Python response.");
            }
        } else {
            ui.label("Click Run STFT to calculate spectrogram.");
        }
    }
    fn frequency_view(&mut self, ui: &mut egui::Ui, blue: Color32, teal: Color32) {
        let capable = self.result["capabilities"]["spectrum"] == true;
        let ready = capable && self.status != "Processing" && self.tx.is_some();
        ui.label("Python DSP | Frequency domain");
        ui.horizontal(|ui| {
            if ui
                .add_enabled(ready, egui::Button::new("FFT Hann"))
                .clicked()
            {
                self.send("fft", json!({"window":"hann"}));
            }
            if ui
                .add_enabled(
                    ready && DATA[self.dataset] != "explosives",
                    egui::Button::new("Welch PSD"),
                )
                .clicked()
            {
                self.send("welch", json!({}));
            }
        });
        ui.label(&self.status);
        if !capable {
            ui.label("Spectrum unavailable: sampling axis must be regular and permitted.");
            return;
        }
        let unit = match self.result["unit"].as_str() {
            Some("s") => "Hz",
            Some("V") => "cycles/V",
            Some("sample_index") => "cycles/sample",
            _ => "unverified",
        };
        let id = format!("{}_{}_{}", self.dataset, self.record, self.channel);
        if self.fft_result.is_object() {
            let s = &self.fft_result;
            ui.heading(format!("FFT amplitude spectrum ({unit})"));
            plot(
                ui,
                &format!("fft_{id}"),
                &s["f"],
                &[("Amplitude", &s["amplitude"], blue)],
            );
            ui.label(format!(
                "Resolution: {} | Grid: {} | Parseval error: {}",
                s["physical_resolution"], s["grid_spacing"], s["parseval_error"]
            ));
        } else {
            ui.label("Click FFT Hann to calculate the amplitude spectrum.");
        }
        if self.welch_result.is_object() {
            let s = &self.welch_result;
            ui.heading(format!("Welch power spectral density ({unit})"));
            plot(
                ui,
                &format!("welch_{id}"),
                &s["f"],
                &[("PSD", &s["psd"], teal)],
            );
        } else if DATA[self.dataset] != "explosives" {
            ui.label("Click Welch PSD to calculate power spectral density.");
        }
        ui.separator();
        self.stft_view(ui);
        ui.heading("Input waveform preview (independent axis)");
    }
    fn filter_view(&mut self, ui: &mut egui::Ui, blue: Color32, teal: Color32, orange: Color32) {
        ui.label("Python DSP | Cleaned input | Filter benchmark");
        ui.label(&self.status);
        let id = format!("{}_{}_{}", self.dataset, self.record, self.channel);
        if !self.result["axis"].is_array() {
            ui.label("Select a recording and wait for loading.");
            return;
        }
        let ready = self.status != "Processing"
            && self.tx.is_some()
            && self.result["audit"]["excluded"] == false
            && DATA[self.dataset] != "fruit";
        let allowed = ready
            && (self.filter < 7
                || (self.result["capabilities"]["hz"] == true
                    && DATA[self.dataset] != "explosives"));
        ui.horizontal(|ui| {
            if ui
                .add_enabled(allowed, egui::Button::new("Apply selected filter"))
                .clicked()
            {
                self.send("filter", self.params());
            }
            if ui
                .add_enabled(
                    ready && DATA[self.dataset] != "explosives",
                    egui::Button::new("Compare smoothing filters"),
                )
                .clicked()
            {
                self.send("compare", json!({"window":self.window}));
            }
        });
        if !ready {
            ui.label("Filtering unavailable while loading, for excluded signals, or asynchronous Fruit streams.");
        }
        let r = &self.filter_result;
        let has_filter = r["residual"].is_array() && r["filtered"].is_array();
        ui.heading("Raw / Cleaned / Filtered");
        plot(
            ui,
            &format!("filter_input_{id}"),
            &self.result["axis"],
            &[
                ("Raw", &self.result["raw"], Color32::GRAY),
                ("Cleaned", &self.result["cleaned"], blue),
                ("Filtered", &r["filtered"], teal),
            ],
        );
        if has_filter {
            ui.label(format!("Last computed filter: {}", self.filter_label));
            ui.heading("Residual: cleaned input minus filtered output");
            plot(
                ui,
                &format!("filter_residual_{id}"),
                &r["axis"],
                &[("Residual", &r["residual"], orange)],
            );
            if let Some(d) = r["diagnostic"].as_str() {
                ui.label(d);
            }
            let h = &r["response"];
            if h["f"].is_array() {
                let unit = match r["unit"].as_str() {
                    Some("s") => "Hz",
                    Some("V") => "cycles/V",
                    _ => "cycles/sample",
                };
                ui.heading(format!("Magnitude response ({unit})"));
                plot(
                    ui,
                    &format!("filter_response_{id}"),
                    &h["f"],
                    &[("Magnitude dB", &h["db"], Color32::from_rgb(110, 65, 170))],
                );
                ui.heading("Phase response (rad)");
                plot(
                    ui,
                    &format!("filter_phase_{id}"),
                    &h["f"],
                    &[("Phase rad", &h["phase"], blue)],
                );
                ui.heading("Group delay (samples)");
                plot(
                    ui,
                    &format!("filter_delay_{id}"),
                    &h["f"],
                    &[("Delay samples", &h["group_delay"], teal)],
                );
            } else if r["local_deviation"].is_array() {
                ui.heading("Local absolute deviation |x - y|");
                plot(
                    ui,
                    &format!("filter_deviation_{id}"),
                    &r["axis"],
                    &[("Deviation", &r["local_deviation"], orange)],
                );
            }
        } else {
            ui.label("Choose a filter and click Apply to calculate diagnostics.");
        }
        if let Some(rows) = self.compare_result.as_array() {
            ui.heading("Adaptive comparison (last computed window)");
            egui::ScrollArea::horizontal()
                .id_salt("filter_table")
                .show(ui, |ui| {
                    egui::Grid::new("filter_benchmark")
                        .striped(true)
                        .show(ui, |ui| {
                            for title in [
                                "Method",
                                "Score",
                                "Roughness",
                                "Peak change %",
                                "AUC change %",
                                "RMSE",
                                "Time ms",
                            ] {
                                ui.strong(title);
                            }
                            ui.end_row();
                            for row in rows {
                                ui.label(row["method"].as_str().unwrap_or("Unknown"));
                                for k in [
                                    "score",
                                    "roughness_ratio",
                                    "peak_amplitude_change_pct",
                                    "auc_change_pct",
                                    "residual_rmse",
                                    "execution_time_ms",
                                ] {
                                    ui.label(
                                        row[k]
                                            .as_f64()
                                            .map(|x| format!("{x:.5}"))
                                            .unwrap_or_else(|| "N/A".into()),
                                    );
                                }
                                ui.end_row();
                            }
                        });
                });
        }
    }
    fn convolution_view(&mut self, ui: &mut egui::Ui, blue: Color32, teal: Color32) {
        let modes = ["same", "full", "valid"];
        let boundaries = ["zero", "reflect", "edge"];
        ui.label("Python DSP | Convolution of cleaned input");
        ui.label(&self.status);
        ui.horizontal(|ui| {
            ui.label("Kernel coefficients (comma separated)");
            ui.text_edit_singleline(&mut self.conv_kernel);
        });
        egui::ComboBox::from_id_salt("conv_mode")
            .selected_text(modes[self.conv_mode])
            .show_ui(ui, |ui| {
                for (i, m) in modes.iter().enumerate() {
                    ui.selectable_value(&mut self.conv_mode, i, *m);
                }
            });
        if self.conv_mode != 0 {
            self.conv_boundary = 0;
        }
        ui.add_enabled_ui(self.conv_mode == 0, |ui| {
            egui::ComboBox::from_id_salt("conv_boundary")
                .selected_text(boundaries[self.conv_boundary])
                .show_ui(ui, |ui| {
                    for (i, b) in boundaries.iter().enumerate() {
                        ui.selectable_value(&mut self.conv_boundary, i, *b);
                    }
                });
        });
        let ready = self.status != "Processing"
            && self.tx.is_some()
            && self.result["audit"]["excluded"] == false
            && self.result["audit"]["regular"] == true
            && DATA[self.dataset] != "fruit";
        if ui
            .add_enabled(ready, egui::Button::new("Run convolution"))
            .clicked()
        {
            self.send("convolution", json!({"lab":true,"kernel_text":self.conv_kernel,"mode":modes[self.conv_mode],"boundary":boundaries[self.conv_boundary]}));
        }
        if !ready {
            ui.label("Requires a regular, non-excluded signal; asynchronous Fruit is blocked.");
        }
        let id = format!("{}_{}_{}", self.dataset, self.record, self.channel);
        if self.result["axis"].is_array() {
            ui.heading("Input signal");
            plot(
                ui,
                &format!("conv_input_{id}"),
                &self.result["axis"],
                &[
                    ("Raw", &self.result["raw"], Color32::GRAY),
                    ("Cleaned", &self.result["cleaned"], blue),
                ],
            );
        }
        let r = &self.conv_result;
        if r.is_object() {
            ui.label(format!(
                "Last computed: {} | boundary {} | output samples {} | unit {}",
                r["mode"], r["boundary"], r["output_length"], r["unit"]
            ));
            ui.heading("Kernel (sample index)");
            plot(
                ui,
                &format!("conv_kernel_{id}"),
                &r["kernel_axis"],
                &[("Kernel", &r["kernel"], blue)],
            );
            ui.heading("Convolution output");
            plot(
                ui,
                &format!("conv_output_{id}"),
                &r["axis"],
                &[("Output", &r["output"], teal)],
            );
            ui.label(format!("Manual vs SciPy max error: {}", r["max_error"]));
            ui.heading("Kernel magnitude response (cycles/sample)");
            plot(
                ui,
                &format!("conv_response_{id}"),
                &r["frequency"],
                &[("Magnitude dB", &r["db"], Color32::from_rgb(110, 65, 170))],
            );
            ui.label("Kernel response only; finite-record boundary handling is not globally LTI.");
            ui.label(format!(
                "Causal kernel nominal delay (samples, symmetric only): {}",
                r["delay_samples"]
            ));
        } else {
            ui.label("Run convolution to calculate output.");
        }
    }
    fn feature_view(&mut self, ui: &mut egui::Ui) {
        ui.label("Python DSP | Selected cleaned channel | Descriptive features");
        let allowed = DATA[self.dataset] != "explosives"
            && self.result["audit"]["excluded"] == false
            && self.status != "Processing"
            && self.tx.is_some();
        if ui
            .add_enabled(allowed, egui::Button::new("Extract features"))
            .clicked()
        {
            self.feature_result = Value::Null;
            self.send("features", json!({"lab":true}));
        }
        ui.label(&self.status);
        if DATA[self.dataset] == "explosives" {
            ui.label("Restricted generic waveform mode: feature extraction blocked.");
            return;
        }
        let r = &self.feature_result;
        if let Some(rows) = r["rows"].as_array() {
            ui.label(format!(
                "Samples: {} | Axis: {}",
                r["n_samples"], r["axis_unit"]
            ));
            egui::ScrollArea::vertical()
                .id_salt("feature_table")
                .max_height(320.0)
                .show(ui, |ui| {
                    egui::Grid::new("feature_values")
                        .striped(true)
                        .num_columns(3)
                        .show(ui, |ui| {
                            ui.strong("Feature");
                            ui.strong("Value");
                            ui.strong("Unit");
                            ui.end_row();
                            for row in rows {
                                ui.label(row["name"].as_str().unwrap_or(""));
                                ui.monospace(
                                    row["value"]
                                        .as_f64()
                                        .map_or_else(|| "N/A".into(), |v| format!("{v:.6e}")),
                                );
                                ui.label(row["unit"].as_str().unwrap_or(""));
                                ui.end_row();
                            }
                        });
                });
            if let Some(notes) = r["notes"].as_array() {
                for note in notes {
                    ui.label(note.as_str().unwrap_or(""));
                }
            }
        } else {
            ui.label("Click Extract features to calculate a feature table.");
        }
        ui.separator();
        ui.heading("Input waveform preview");
    }
    fn pca_view(&mut self, ui: &mut egui::Ui, blue: Color32, teal: Color32) {
        ui.label("Exploratory recording-level PCA | StandardScaler + full SVD");
        let allowed = matches!(
            DATA[self.dataset],
            "beef" | "pork" | "nh3_h2" | "polymer" | "staircase"
        );
        if !allowed {
            ui.label(
                "PCA unavailable: restricted dataset or unverified comparable feature schema.",
            );
            return;
        }
        if ui
            .add_enabled(
                self.tx.is_some() && self.status != "Processing" && !self.records.is_empty(),
                egui::Button::new("Run PCA across recordings"),
            )
            .clicked()
        {
            self.pca_result = Value::Null;
            self.send("pca_lab", json!({}));
        }
        ui.label(&self.status);
        let r = &self.pca_result;
        if !r.is_object() {
            ui.label("Run PCA to display score plot, scree plot and component weights.");
            return;
        }
        ui.label(format!(
            "Unique recordings: {} | Retained features: {}",
            r["n_records"], r["n_features"]
        ));
        ui.label(r["note"].as_str().unwrap_or(""));
        ui.heading("PCA score plot");
        if let (Some(a), Some(b)) = (r["pc1"].as_array(), r["pc2"].as_array()) {
            let points: Vec<[f64; 2]> = a
                .iter()
                .zip(b)
                .filter_map(|(x, y)| Some([x.as_f64()?, y.as_f64()?]))
                .collect();
            Plot::new(format!("pca_scores_{}", self.dataset))
                .height(280.0)
                .show(ui, |p| {
                    p.points(
                        egui_plot::Points::new("Recordings", PlotPoints::from(points))
                            .color(blue)
                            .radius(4.0),
                    );
                });
        }
        ui.label(format!(
            "PC1: {}% | PC2: {}%",
            r["explained_pct"][0], r["explained_pct"][1]
        ));
        ui.heading("Explained variance / Scree plot (%)");
        plot(
            ui,
            &format!("pca_scree_{}", self.dataset),
            &r["components"],
            &[
                ("Individual %", &r["explained_pct"], blue),
                ("Cumulative %", &r["cumulative_pct"], teal),
            ],
        );
        ui.heading("Top component weights (absolute rank)");
        if let Some(rows) = r["loadings"].as_array() {
            egui::Grid::new("pca_loadings")
                .striped(true)
                .num_columns(3)
                .show(ui, |ui| {
                    ui.strong("PC");
                    ui.strong("Feature");
                    ui.strong("Weight");
                    ui.end_row();
                    for row in rows {
                        ui.label(row["pc"].to_string());
                        ui.label(row["feature"].as_str().unwrap_or(""));
                        ui.label(
                            row["weight"]
                                .as_f64()
                                .map_or_else(|| "N/A".into(), |v| format!("{v:.6}")),
                        );
                        ui.end_row();
                    }
                });
        }
        if let Some(rows) = r["skipped"].as_array() {
            ui.collapsing(format!("Excluded recordings ({})", rows.len()), |ui| {
                for row in rows {
                    ui.label(format!("{}: {}", row["recording"], row["reason"]));
                }
            });
        }
    }
    fn specific_view(&mut self, ui: &mut egui::Ui, blue: Color32) {
        ui.label("Recording-specific provenance and physical-axis diagnostics | Python engine");
        if ui
            .add_enabled(
                self.tx.is_some() && self.status != "Processing" && !self.records.is_empty(),
                egui::Button::new("Run dataset diagnostics"),
            )
            .clicked()
        {
            self.specific_result = Value::Null;
            self.send("dataset_specific_lab", json!({}));
        }
        ui.label(&self.status);
        let r = &self.specific_result;
        if let Some(rows) = r["rows"].as_array() {
            egui::Grid::new("specific_diagnostics")
                .striped(true)
                .num_columns(3)
                .show(ui, |ui| {
                    ui.strong("Diagnostic");
                    ui.strong("Value");
                    ui.strong("Unit");
                    ui.end_row();
                    for row in rows {
                        ui.label(row["name"].as_str().unwrap_or(""));
                        let v = &row["value"];
                        ui.label(if v.is_null() {
                            "N/A".into()
                        } else if let Some(t) = v.as_str() {
                            t.to_owned()
                        } else {
                            v.to_string()
                        });
                        ui.label(row["unit"].as_str().unwrap_or(""));
                        ui.end_row();
                    }
                });
            if let Some(notes) = r["notes"].as_array() {
                for note in notes {
                    ui.label(note.as_str().unwrap_or(""));
                }
            }
            if let Some(charts) = r["charts"].as_array() {
                for (i, chart) in charts.iter().enumerate() {
                    let title = chart["title"].as_str().unwrap_or("Diagnostic");
                    ui.heading(title);
                    ui.label(format!("X: {} | Y: {}", chart["xunit"], chart["yunit"]));
                    let id = format!(
                        "specific_{}_{}_{}_{}",
                        self.dataset, self.record, self.channel, i
                    );
                    if chart["scatter"] == true {
                        if let (Some(xs), Some(ys)) = (chart["x"].as_array(), chart["y"].as_array())
                        {
                            let points: Vec<[f64; 2]> = xs
                                .iter()
                                .zip(ys)
                                .filter_map(|(x, y)| Some([x.as_f64()?, y.as_f64()?]))
                                .collect();
                            Plot::new(id).height(220.0).show(ui, |p| {
                                p.points(
                                    egui_plot::Points::new(title, PlotPoints::from(points))
                                        .color(blue)
                                        .radius(3.0),
                                );
                            });
                        }
                    } else {
                        plot(ui, &id, &chart["x"], &[(title, &chart["y"], blue)]);
                    }
                }
            }
        } else {
            ui.label("Run dataset diagnostics to inspect the selected recording.");
        }
        ui.separator();
        ui.heading("Input waveform preview");
    }
    fn ml_view(&mut self, ui: &mut egui::Ui, blue: Color32) {
        let allowed = matches!(DATA[self.dataset], "beef" | "nh3_h2");
        ui.label("Ridge regression | GroupKFold | train-only scaling");
        if !allowed {
            ui.label("Blocked: verified supervised target/group protocol unavailable.");
        }
        if ui
            .add_enabled(
                allowed
                    && self.tx.is_some()
                    && self.status != "Processing"
                    && !self.records.is_empty(),
                egui::Button::new("Run grouped regression"),
            )
            .clicked()
        {
            self.ml_result = Value::Null;
            self.send("ml_lab", json!({}));
        }
        ui.label(&self.status);
        let r = &self.ml_result;
        if let Some(rows) = r["rows"].as_array() {
            ui.label(format!(
                "Samples: {} | Groups: {} | Folds: {}",
                r["samples"],
                r["groups"],
                r["folds"].as_array().map_or(0, Vec::len)
            ));
            for row in rows {
                ui.heading(row["target"].as_str().unwrap_or("Target"));
                for key in [
                    "mae",
                    "rmse",
                    "r2",
                    "mean_baseline_rmse",
                    "shuffled_baseline_rmse",
                ] {
                    ui.label(format!("{}: {}", key, row[key]));
                }
            }
            if let Some(charts) = r["charts"].as_array() {
                for (i, chart) in charts.iter().enumerate() {
                    let title = chart["target"].as_str().unwrap_or("Target");
                    ui.heading(format!("Actual vs predicted: {title}"));
                    ui.label("X: Actual | Y: Held-out prediction");
                    if let (Some(xs), Some(ys)) =
                        (chart["actual"].as_array(), chart["predicted"].as_array())
                    {
                        let points: Vec<[f64; 2]> = xs
                            .iter()
                            .zip(ys)
                            .filter_map(|(x, y)| Some([x.as_f64()?, y.as_f64()?]))
                            .collect();
                        Plot::new(format!("ml_{}_{}", self.dataset, i))
                            .height(250.0)
                            .show(ui, |p| {
                                p.points(
                                    egui_plot::Points::new(title, PlotPoints::from(points))
                                        .color(blue)
                                        .radius(3.0),
                                );
                            });
                    }
                }
            }
            ui.label(r["notes"].as_str().unwrap_or(""));
            ui.label(format!("Excluded recordings: {}", r["excluded"]));
        }
        ui.separator();
        ui.label("LDA / k-NN / confusion matrix: not enabled without verified class labels and independent groups.");
    }
    fn validation_view(&self, ui: &mut egui::Ui) {
        let r = &self.result;
        let n = r["axis"].as_array().map_or(0, Vec::len);
        let raw = r["raw"].as_array().map_or(0, Vec::len);
        let cleaned = r["cleaned"].as_array().map_or(0, Vec::len);
        let ok = n > 0 && n == raw && n == cleaned;
        let blue = Color32::from_rgb(37, 99, 235);
        let green = Color32::from_rgb(21, 150, 109);
        let amber = Color32::from_rgb(217, 119, 6);
        ui.label("Dataset integrity and computational diagnostics");
        ui.horizontal_wrapped(|ui| {
            dashboard_card(ui, "AXIS SAMPLES", &n.to_string(), blue);
            dashboard_card(
                ui,
                "CORRECTED",
                &r["audit"]["n_corrected"]
                    .as_u64()
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "--".into()),
                amber,
            );
            dashboard_card(
                ui,
                "INVALID",
                &r["audit"]["n_invalid"]
                    .as_u64()
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "--".into()),
                blue,
            );
            dashboard_card(
                ui,
                "DIMENSIONS",
                if ok { "PASS" } else { "Pending" },
                if ok { green } else { amber },
            );
        });
        ui.add_space(12.0);
        ui.heading("Signal integrity preview");
        plot(
            ui,
            "validation_waveform",
            &r["axis"],
            &[
                ("Raw", &r["raw"], Color32::GRAY),
                ("Cleaned", &r["cleaned"], blue),
            ],
        );
        ui.label(format!(
            "Independent axis: {} | Raw: {raw} | Cleaned: {cleaned}",
            r["unit"]
        ));
        ui.add_space(12.0);
        ui.heading("Data quality audit");
        dashboard_table(ui, "validation_audit", &r["audit"]);
        ui.heading("Dataset capabilities");
        dashboard_table(ui, "validation_capabilities", &r["capabilities"]);
        ui.small("Runtime dimension check only. Run python -m pytest tests -v and cargo test independently.");
    }
    fn export_view(&mut self, ui: &mut egui::Ui) {
        ui.label("Export cached results without recomputing filters or models.");
        if ui
            .add_enabled(
                self.result["axis"].is_array() && self.tx.is_some() && self.status != "Processing",
                egui::Button::new("Export analysis snapshot"),
            )
            .clicked()
        {
            let results = json!({"waveform": self.result, "ml_result": self.ml_result, "specific_result": self.specific_result, "pca_result": self.pca_result, "feature_result": self.feature_result, "stft_result": self.stft_result, "conv_result": self.conv_result, "filter_result": self.filter_result, "compare_result": self.compare_result, "fft_result": self.fft_result, "welch_result": self.welch_result});
            self.send("export_snapshot", json!({"results":results}));
        }
        ui.label(&self.status);
        if let Some(files) = self.export_result["files"].as_array() {
            for f in files {
                ui.label(f.as_str().unwrap_or(""));
            }
        }
    }
    fn params(&self) -> Value {
        json!({"method":FILTERS[self.filter],"window":self.window,"cutoff":self.cutoff,"high":self.high})
    }
}
// STEP 16B dashboard redesign
fn dashboard_card(ui: &mut egui::Ui, label: &str, value: &str, accent: Color32) {
    egui::Frame::new()
        .fill(Color32::WHITE)
        .stroke(egui::Stroke::new(1.0, Color32::from_rgb(220, 228, 236)))
        .corner_radius(8)
        .inner_margin(14)
        .show(ui, |ui| {
            ui.set_min_width(105.0);
            ui.label(
                RichText::new(label)
                    .size(11.0)
                    .color(Color32::from_rgb(100, 116, 139))
                    .strong(),
            );
            ui.label(RichText::new(value).size(25.0).color(accent).strong());
        });
}
fn dashboard_table(ui: &mut egui::Ui, id: &str, data: &Value) {
    egui::Frame::new()
        .fill(Color32::WHITE)
        .corner_radius(8)
        .inner_margin(12)
        .stroke(egui::Stroke::new(1.0, Color32::from_rgb(220, 228, 236)))
        .show(ui, |ui| {
            if let Some(fields) = data.as_object() {
                egui::Grid::new(id)
                    .num_columns(2)
                    .striped(true)
                    .spacing([24.0, 9.0])
                    .show(ui, |ui| {
                        ui.strong("Parameter");
                        ui.strong("Value");
                        ui.end_row();
                        for (k, v) in fields {
                            ui.label(k.replace('_', " "));
                            let text = v
                                .as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| v.to_string());
                            ui.label(text);
                            ui.end_row();
                        }
                    });
            } else {
                ui.label("No data loaded.");
            }
        });
}
// STEP 16C scientific plot cards
fn plot(ui: &mut egui::Ui, id: &str, x: &Value, ys: &[(&str, &Value, Color32)]) {
    let series: Vec<(&str, Vec<[f64; 2]>, Color32)> = ys
        .iter()
        .filter_map(|(name, y, color)| {
            let a = x.as_array()?;
            let b = y.as_array()?;
            if a.len() != b.len() {
                return None;
            }
            let points: Vec<[f64; 2]> = a
                .iter()
                .zip(b)
                .filter_map(|(x, y)| {
                    let x = x.as_f64()?;
                    let y = y.as_f64()?;
                    (x.is_finite() && y.is_finite()).then_some([x, y])
                })
                .collect();
            if points.is_empty() {
                None
            } else {
                Some((*name, points, *color))
            }
        })
        .collect();
    egui::Frame::new().fill(Color32::WHITE)
        .stroke(egui::Stroke::new(1.0, Color32::from_rgb(220,228,236)))
        .corner_radius(9).inner_margin(12).show(ui, |ui| {
            ui.set_min_width(ui.available_width().max(0.0));
            ui.horizontal_wrapped(|ui| {
                let heading = ys.iter().map(|(name,_,_)| *name).collect::<Vec<_>>().join(" / ");
                ui.label(RichText::new(heading).size(15.0).strong().color(Color32::from_rgb(16,31,60)));
                if let Some((_,points,_)) = series.first() {
                    ui.label(RichText::new(format!("{} plotted points",points.len())).small().color(Color32::from_rgb(100,116,139)));
                }
            });
            ui.separator();
            if series.is_empty() {
                ui.add_space(18.0);
                ui.label(RichText::new("No plottable data").strong());
                ui.label("Load a recording or run the analysis for this workspace. Missing or unequal-length series are not plotted.");
                ui.add_space(18.0);
            } else {
                ui.visuals_mut().override_text_color = Some(Color32::from_rgb(51,65,85));
                Plot::new(id).height(260.0).legend(egui_plot::Legend::default()).show(ui, |p| {
                    for (name,points,color) in series {
                        p.line(Line::new(name, PlotPoints::from(points)).color(color).width(1.6));
                    }
                });
            }
        });
    ui.add_space(10.0);
}

// STEP 16D workspace layout
const WORKSPACE_GUIDES: [(&str, &str); 14] = [
    ("DATA LIBRARY", "Choose a dataset to begin an experiment."),
    (
        "SIGNAL VIEWER",
        "Inspect the selected recording and channel in its native units.",
    ),
    (
        "QUALITY CONTROL",
        "Review invalid samples, corrections and sampling integrity.",
    ),
    (
        "SIGNAL ALGEBRA",
        "Select compatible input channels and compute an operation.",
    ),
    (
        "KERNEL LAB",
        "Configure kernel coefficients, convolution mode and boundary.",
    ),
    (
        "FILTER DESIGN",
        "Configure the filter in Inspector and examine the resulting response.",
    ),
    (
        "SPECTRAL LAB",
        "Compute FFT, Welch PSD or STFT where the dataset permits.",
    ),
    (
        "FEATURE EXTRACTION",
        "Extract permitted numerical descriptors for the selected channel.",
    ),
    (
        "DIMENSION REDUCTION",
        "Explore recording-level variation using principal components.",
    ),
    (
        "DATASET DIAGNOSTICS",
        "Inspect dataset-specific provenance and physical-axis diagnostics.",
    ),
    (
        "ELIGIBILITY REVIEW",
        "Cross-batch compensation requires verified matched conditions.",
    ),
    (
        "PREDICTIVE ANALYTICS",
        "Evaluate permitted targets with recording-group validation.",
    ),
    (
        "INTEGRITY AUDIT",
        "Inspect runtime checks independently of mathematical unit tests.",
    ),
    (
        "EXPORT MANAGER",
        "Save the available analysis snapshot without recomputing it.",
    ),
];
fn workspace_intro(ui: &mut egui::Ui, page: usize) {
    let (section, description) = WORKSPACE_GUIDES[page];
    ui.label(
        RichText::new(section)
            .size(11.0)
            .strong()
            .color(Color32::from_rgb(37, 99, 235)),
    );
    ui.label(RichText::new(description).color(Color32::from_rgb(71, 85, 105)));
    ui.add_space(8.0);
}
fn signal_summary(ui: &mut egui::Ui, r: &Value) {
    let blue = Color32::from_rgb(37, 99, 235);
    let count = |key: &str| {
        r[key]
            .as_array()
            .map(|v| v.len().to_string())
            .unwrap_or_else(|| "--".into())
    };
    let value = |key: &str| {
        r["audit"][key]
            .as_u64()
            .map(|v| v.to_string())
            .unwrap_or_else(|| "--".into())
    };
    ui.horizontal_wrapped(|ui| {
        dashboard_card(ui, "SAMPLES", &count("axis"), blue);
        dashboard_card(ui, "CHANNELS", &count("channels"), blue);
        dashboard_card(
            ui,
            "CORRECTED",
            &value("n_corrected"),
            Color32::from_rgb(180, 83, 9),
        );
        dashboard_card(ui, "AXIS", r["unit"].as_str().unwrap_or("--"), blue);
    });
    ui.add_space(10.0);
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.receive();
        let navy = Color32::from_rgb(16, 31, 60);
        let blue = Color32::from_rgb(9, 100, 235);
        let teal = Color32::from_rgb(0, 138, 125);
        let orange = Color32::from_rgb(205, 97, 20);
        let old = self.dataset;
        egui::TopBottomPanel::top("header")
            .frame(egui::Frame::new().fill(navy).inner_margin(16))
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.label(
                        RichText::new("MULTI SIGNAL LAB DATA V1")
                            .size(23.0)
                            .strong()
                            .color(Color32::WHITE),
                    );
                    ui.label(
                        RichText::new("V2.0  |  Scientific Signal Processing")
                            .color(Color32::from_rgb(190, 205, 225)),
                    );
                });
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("dataset")
                        .selected_text(format!("{:02} {}", self.dataset + 1, DATA[self.dataset]))
                        .show_ui(ui, |ui| {
                            for (i, d) in DATA.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.dataset,
                                    i,
                                    format!("{:02} {d}", i + 1),
                                );
                            }
                        });
                    let prev = self.record;
                    egui::ComboBox::from_id_salt("record")
                        .width(250.0)
                        .selected_text(
                            self.records
                                .get(self.record)
                                .map(String::as_str)
                                .unwrap_or("No recording"),
                        )
                        .show_ui(ui, |ui| {
                            for (i, r) in self.records.iter().enumerate() {
                                ui.selectable_value(&mut self.record, i, r);
                            }
                        });
                    if prev != self.record {
                        self.result = Value::Null;
                        self.channel = 0;
                        self.load();
                    }
                    if ui.button("Sidebar").clicked() {
                        self.side = !self.side;
                    }
                    if ui.button("Inspector").clicked() {
                        self.inspector = !self.inspector;
                    }
                    ui.label(RichText::new(&self.status).color(Color32::WHITE));
                });
            });
        if old != self.dataset {
            self.generation += 1;
            self.records.clear();
            self.result = Value::Null;
            self.record = 0;
            self.channel = 0;
            self.send("list", json!({}));
        }
        egui::TopBottomPanel::bottom("status")
            .frame(egui::Frame::new().fill(navy).inner_margin(8))
            .show(ctx, |ui| {
                ui.visuals_mut().override_text_color = Some(Color32::WHITE);
                ui.label(format!(
                    "Python DSP | Rust GUI | {} | {} | Channel {} | {}",
                    DATA[self.dataset],
                    self.result["unit"],
                    self.channel + 1,
                    self.status
                ));
            });
        if self.side {
            egui::SidePanel::left("nav")
                .default_width(225.0)
                .frame(egui::Frame::new().fill(Color32::WHITE).inner_margin(10))
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("step16_nav")
                        .show(ui, |ui| {
                            ui.label(
                                RichText::new("WORKSPACE")
                                    .size(12.0)
                                    .strong()
                                    .color(Color32::from_rgb(100, 116, 139)),
                            );
                            for (i, n) in PAGES.iter().enumerate() {
                                if let Some(group) = match i {
                                    0 => Some("GENERAL"),
                                    3 => Some("SIGNAL PROCESSING"),
                                    8 => Some("ADVANCED ANALYTICS"),
                                    12 => Some("SYSTEM"),
                                    _ => None,
                                } {
                                    ui.add_space(10.0);
                                    ui.label(
                                        RichText::new(group)
                                            .size(10.0)
                                            .strong()
                                            .color(Color32::from_rgb(100, 116, 139)),
                                    );
                                }
                                let selected = self.page == i;
                                let fill = if selected {
                                    Color32::from_rgb(232, 240, 255)
                                } else {
                                    Color32::WHITE
                                };
                                let text = RichText::new(format!("{:02}   {n}", i + 1))
                                    .size(13.0)
                                    .color(if selected {
                                        Color32::from_rgb(37, 99, 235)
                                    } else {
                                        Color32::from_rgb(51, 65, 85)
                                    });
                                let button = egui::Button::new(text)
                                    .fill(fill)
                                    .stroke(egui::Stroke::NONE)
                                    .corner_radius(5)
                                    .min_size(egui::vec2(ui.available_width(), 29.0));
                                if ui.add(button).clicked() {
                                    self.page = i;
                                }
                            }
                        });
                });
        }
        if self.inspector {
            egui::SidePanel::right("inspector")
                .default_width(270.0)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("step16_inspector")
                        .show(ui, |ui| {
                            ui.heading("Dataset inspector");
                            ui.separator();
                            let prev = self.channel;
                            egui::ComboBox::from_id_salt("channel")
                                .selected_text(format!("Channel {}", self.channel + 1))
                                .show_ui(ui, |ui| {
                                    if let Some(cs) = self.result["channels"].as_array() {
                                        for (i, c) in cs.iter().enumerate() {
                                            ui.selectable_value(
                                                &mut self.channel,
                                                i,
                                                c.as_str().unwrap_or("channel"),
                                            );
                                        }
                                    }
                                });
                            if prev != self.channel {
                                self.result = Value::Null;
                                self.load();
                            }
                            ui.add_space(10.0);
                            if self.page == 5 {
                                egui::ComboBox::from_id_salt("filter")
                                    .selected_text(FILTERS[self.filter])
                                    .show_ui(ui, |ui| {
                                        for (i, m) in FILTERS.iter().enumerate() {
                                            ui.selectable_value(&mut self.filter, i, *m);
                                        }
                                    });
                                ui.add(
                                    egui::Slider::new(&mut self.window, 1..=101)
                                        .step_by(2.0)
                                        .text("Window"),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut self.cutoff)
                                        .speed(0.001)
                                        .prefix("Cutoff Hz "),
                                );
                                ui.add(
                                    egui::DragValue::new(&mut self.high)
                                        .speed(0.001)
                                        .prefix("Upper Hz "),
                                );
                                let hz = self.result["capabilities"]["hz"] == true;
                                let restricted = DATA[self.dataset] == "explosives";
                                let allowed = self.status != "Processing"
                                    && self.tx.is_some()
                                    && self.result["audit"]["excluded"] == false
                                    && DATA[self.dataset] != "fruit"
                                    && (self.filter < 7 || (hz && !restricted));
                                if ui
                                    .add_enabled(allowed, egui::Button::new("Apply filter"))
                                    .clicked()
                                {
                                    self.send("filter", self.params());
                                }
                                ui.separator();
                                ui.heading("Signal Metrics");
                                if let Some(m) = self.filter_result["metrics"].as_object() {
                                    for (k, v) in m {
                                        ui.label(format!("{k}: {v}"));
                                    }
                                }
                            } else {
                                ui.label(RichText::new("RECORDING CONTEXT").small().strong());
                                ui.label(format!("Dataset: {}", DATA[self.dataset]));
                                ui.label(format!(
                                    "Axis: {}",
                                    self.result["unit"].as_str().unwrap_or("Unknown")
                                ));
                                ui.separator();
                                dashboard_table(ui, "inspector_caps", &self.result["capabilities"]);
                            }
                        });
                });
        }
        egui::CentralPanel::default()
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(241, 245, 249))
                    .inner_margin(16),
            )
            .show(ctx, |ui| {
                ui.heading(RichText::new(PAGES[self.page]).color(navy).size(27.0).strong());
                workspace_intro(ui,self.page);
                if self.status == "Processing" {
                    ui.horizontal(|ui| { ui.spinner(); ui.label("Python is computing the requested analysis..."); });
                } else if self.status != "Backend connected" {
                    ui.label(RichText::new(&self.status).color(orange));
                }
                ui.separator();
                egui::ScrollArea::vertical().id_salt(("workspace", self.page)).show(ui, |ui| {
match self.page {
    0 => {
        ui.label("ITS | Sistem Pengolahan Sinyal");
        ui.horizontal_wrapped(|ui| {
            dashboard_card(ui,"DATASETS",&DATA.len().to_string(),blue);
            dashboard_card(ui,"WORKSPACES",&PAGES.len().to_string(),blue);
        });
        ui.add_space(10.0);
        ui.heading("Dataset library");
        let names = ["Beef cuts", "Pork adulteration", "NH3-H2 mixture", "Restricted waveform", "Polymer arrays", "Heater staircase", "Calibration", "Fruit streams"];
        ui.horizontal_wrapped(|ui| {
            for (i, name) in names.iter().enumerate() {
                egui::Frame::new().fill(Color32::WHITE).corner_radius(8).inner_margin(12)
                    .stroke(egui::Stroke::new(1.0,Color32::from_rgb(220,228,236))).show(ui, |ui| {
                    ui.set_min_width(150.0);
                    ui.label(RichText::new(format!("DATASET {:02}",i+1)).small().color(blue));
                    ui.strong(*name);
                    if ui.add_enabled(self.status != "Processing",egui::Button::new("Open dataset")).clicked() {
                        self.dataset=i; self.generation+=1; self.records.clear(); self.result=Value::Null; self.record=0; self.channel=0;
                        self.send("list",json!({})); self.page=1;
                    }
                });
            }
        });
        ui.add_space(12.0);
        ui.label("Raw / Cleaning / Filtering / Features / Validation / Export");
    }
    1 => {
        signal_summary(ui,&self.result);
        ui.heading("Recording viewer");
        plot(ui,"waveform",&self.result["axis"],&[("Raw",&self.result["raw"],Color32::GRAY),("Cleaned",&self.result["cleaned"],blue)]);
        ui.label(format!("Independent axis: {}",self.result["unit"]));
        ui.heading("Available capabilities");
        dashboard_table(ui,"explorer_caps",&self.result["capabilities"]);
    }
    2 => {
        signal_summary(ui,&self.result);
        ui.heading("Before / after cleaning");
        plot(ui,"quality_waveform",&self.result["axis"],&[("Raw",&self.result["raw"],Color32::GRAY),("Cleaned",&self.result["cleaned"],blue)]);
        ui.heading("Quality audit"); dashboard_table(ui,"quality_audit",&self.result["audit"]);
    }
    3 => { self.operations_view(ui,blue,teal,orange); }
    4 => { self.convolution_view(ui,blue,teal); }
    5 => { self.filter_view(ui,blue,teal,orange); }
    6 => {
        self.frequency_view(ui,blue,teal);
        plot(ui,"frequency_input_preview",&self.result["axis"],&[("Cleaned",&self.result["cleaned"],blue)]);
    }
    7 => { self.feature_view(ui); }
    8 => { self.pca_view(ui,blue,teal); }
    9 => {
        self.specific_view(ui,blue);
        plot(ui,"specific_input_preview",&self.result["axis"],&[("Cleaned",&self.result["cleaned"],blue)]);
    }
    10 => {
        egui::Frame::new().fill(Color32::WHITE).corner_radius(8).inner_margin(16).show(ui, |ui| {
            ui.label(RichText::new("COMPENSATION NOT AVAILABLE").strong().color(Color32::from_rgb(180,83,9)));
            ui.label("No verified matched cross-batch conditions have been established for this application.");
            ui.label("Requirements: verified batch identity, matching conditions, and held-out evaluation.");
            ui.label("No compensation or improvement metric is generated here.");
            if DATA[self.dataset] == "calibration" {
                ui.heading("Current recording audit"); dashboard_table(ui,"drift_audit",&self.result["audit"]);
            } else { ui.label("Select Calibration to inspect its recording audit."); }
        });
    }
    11 => { self.ml_view(ui,blue); }
    12 => { self.validation_view(ui); }
    13 => { self.export_view(ui); }
    _ => {}
}
if let Some(d)=self.result["diagnostic"].as_str(){ui.label(d);}
                });
            });
        if !self.started {
            self.started = true;
            ctx.request_repaint();
        } else if self.tx.is_none() {
            self.start(ctx.clone());
        }
    }
}
fn main() -> eframe::Result {
    eframe::run_native(
        "MULTI SIGNAL LAB DATA V1",
        eframe::NativeOptions {
            viewport: egui::ViewportBuilder::default().with_inner_size([1440.0, 900.0]),
            ..Default::default()
        },
        Box::new(|cc| {
            // STEP 16 scientific theme
            let mut style = (*cc.egui_ctx.style()).clone();
            style.visuals = egui::Visuals::light();
            style.visuals.panel_fill = Color32::from_rgb(248, 250, 253);
            style.visuals.window_fill = Color32::WHITE;
            style.visuals.faint_bg_color = Color32::from_rgb(238, 244, 250);
            style.visuals.selection.bg_fill = Color32::from_rgb(205, 226, 251);
            style.visuals.selection.stroke = egui::Stroke::new(1.0, Color32::from_rgb(16, 49, 90));
            style.spacing.item_spacing = egui::vec2(8.0, 7.0);
            style.spacing.button_padding = egui::vec2(9.0, 5.0);
            style
                .text_styles
                .insert(egui::TextStyle::Body, egui::FontId::proportional(14.0));
            style
                .text_styles
                .insert(egui::TextStyle::Button, egui::FontId::proportional(14.0));
            style
                .text_styles
                .insert(egui::TextStyle::Heading, egui::FontId::proportional(21.0));
            cc.egui_ctx.set_style(style);
            Ok(Box::new(App::default()))
        }),
    )
}
