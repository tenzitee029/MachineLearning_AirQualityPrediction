/* Danh sách 12 trường số liệu cần kiểm tra hợp lệ */
const FIELDS = {
    co: "co",
    no: "no",
    no2: "no2",
    o3: "o3",
    so2: "so2",
    pm2_5: "pm2_5",
    pm10: "pm10",
    nh3: "nh3",
    temperature: "temperature_C",
    humidity: "humidity_%",
    rainfall: "rain_mm",
    wind_speed: "wind_speed_kmh"
};

/* Bảng ánh xạ màu sắc và mô tả cho 6 nhãn Classification (không liên quan AQI) */
const CATEGORY_META = {
    "Tốt": ["cat-tot", "Xanh lá"],
    "Trung bình": ["cat-trung-binh", "Vàng"],
    "Kém": ["cat-kem", "Cam"],
    "Xấu": ["cat-xau", "Đỏ"],
    "Rất xấu": ["cat-rat-xau", "Tím"],
    "Nguy hại": ["cat-nguy-hai", "Đỏ sẫm"]
};

/* ================= THAM CHIẾU DOM ================= */
const $ = id => document.getElementById(id);

const form = $("predictionForm");
const cards = document.querySelectorAll(".algo-card");
const legends = document.querySelectorAll(".legend-item");

const defaultIcon = $("categoryIconBox").innerHTML;

/* ================= TRẠNG THÁI ỨNG DỤNG ================= */

/* Danh mục mô hình khớp với 3 thẻ giao diện */
let models = {};

let samples = [];
let sampleIndex = 0;
let selectedModel = "random_forest";
let busy = false;
let ready = false;
let toastTimer;

/* ================= TIỆN ÍCH GIAO DIỆN ================= */
function notify(message, isError = false) {
    $("toastText").textContent = message;
    $("toast").classList.toggle("is-error", isError);
    $("toast").classList.add("is-visible");

    clearTimeout(toastTimer);

    toastTimer = setTimeout(() => {
        $("toast").classList.remove("is-visible");
    }, 3000);
}

function setStatus(type, message) {
    $("statusBadge").className = "status-badge";

    if (type) {
        $("statusBadge").classList.add(type);
    }

    $("statusText").textContent = message;
}

/* ================= KHỞI TẠO ĐỒNG HỒ AQI (0 - 500) ================= */

function polarPoint(radius, value) {
    const angle = Math.PI - value / 500 * Math.PI;

    return {
        x: 160 + radius * Math.cos(angle),
        y: 160 - radius * Math.sin(angle)
    };
}

function describeArc(radius, start, end) {
    const p1 = polarPoint(radius, start);
    const p2 = polarPoint(radius, end);

    return `M ${p1.x} ${p1.y} A ${radius} ${radius} 0 0 1 ${p2.x} ${p2.y}`;
}

function svgElement(tag, attributes) {
    const element = document.createElementNS(
        "http://www.w3.org/2000/svg",
        tag
    );

    Object.entries(attributes).forEach(([key, value]) => {
        element.setAttribute(key, value);
    });

    return element;
}

function buildGauge() {
    $("gaugeBaseTrack").setAttribute(
        "d", describeArc(112, 0, 500)
    );

    $("gaugeInnerTrack").setAttribute(
        "d", describeArc(93, 0, 500)
    );

    /* 6 dải màu tham chiếu chuẩn thang 0–500 chỉ nhằm mục đích đọc vị trí kim AQI */
    const bands = [
        [0, 50, "#16a34a"],
        [50, 100, "#eab308"],
        [100, 150, "#f97316"],
        [150, 200, "#dc2626"],
        [200, 300, "#9333ea"],
        [300, 500, "#7f1d1d"]
    ];

    bands.forEach(([start, end, color], i) => {
        const path = svgElement("path", {
            d: describeArc(
                112,
                start + (i === 0 ? 0 : 1.5),
                end - (i === 5 ? 0 : 1.5)
            ),
            fill: "none",
            stroke: color,
            "stroke-width": 16
        });

        $("gaugeSegments").appendChild(path);
    });

    /* Vạch chia mốc số trên đồng hồ */
    [0, 50, 100, 150, 200, 300, 400, 500].forEach(value => {
        const p1 = polarPoint(122, value);
        const p2 = polarPoint(128, value);
        const label = polarPoint(143, value);

        $("gaugeTicks").appendChild(svgElement("line", {
            x1: p1.x,
            y1: p1.y,
            x2: p2.x,
            y2: p2.y,
            stroke: "#64748b",
            "stroke-width": 1.6
        }));

        const text = svgElement("text", {
            x: label.x,
            y: label.y + 4,
            "text-anchor": "middle",
            "font-size": 11,
            "font-weight": 600,
            fill: "#475569"
        });

        text.textContent = value;
        $("gaugeTicks").appendChild(text);
    });
}

function setNeedle(aqi) {
    const value = Math.max(0, Math.min(500, aqi));
    const angle = -90 + value / 500 * 180;

    $("gaugeNeedle").style.transform = `rotate(${angle}deg)`;
}

function clearErrors() {
    form.querySelectorAll(".is-invalid").forEach(element => {
        element.classList.remove("is-invalid");
    });

    form.querySelectorAll(".has-error").forEach(element => {
        element.classList.remove("has-error");
    });

    form.querySelectorAll(".field-error").forEach(element => {
        element.textContent = "";
    });

    $("formAlert").classList.remove("is-visible");
}

function resetResults() {
    setNeedle(0);

    $("aqiValue").textContent = "--";
    $("aqiClampWarning").classList.remove("is-visible");

    $("classificationBox").className = "output-box";
    $("categoryIconBox").innerHTML = defaultIcon;
    $("categoryValue").textContent = "Chưa có kết quả";
    $("categoryPill").textContent = "";
    $("categoryDesc").textContent = "Nhập thông số và nhấn Dự đoán.";

    $("metaModel").textContent = "Mô hình trả về: —";
    $("metaTime").textContent = "Cập nhật: —";
    $("jsonInspector").textContent = "Chưa có dữ liệu dự đoán.";

    $("staleNote").classList.remove("is-visible");

    legends.forEach(item => {
        item.classList.remove("is-active", "is-dimmed");
    });

    setStatus("", "Chờ nhập liệu");
}

function updateControls() {
    cards.forEach(card => {
        const id = card.dataset.algo;
        const available = models[id]?.available === true;

        card.querySelector("input").disabled = busy || !available;
        card.style.opacity = available ? "1" : "0.5";
        card.style.cursor = available && !busy
            ? "pointer"
            : "not-allowed";
    });

    $("predictBtn").disabled =
        !ready || busy || !models[selectedModel]?.available;

    $("sampleBtn").disabled = busy || samples.length === 0;
    $("resetBtn").disabled = busy;

    form.querySelectorAll("input").forEach(input => {
        input.disabled = busy;
    });
}

/* ================= CHỌN THUẬT TOÁN ================= */

function selectModel(id) {
    if (busy || !models[id]?.available) {
        return;
    }

    selectedModel = id;

    cards.forEach(card => {
        const selected = card.dataset.algo === id;

        card.classList.toggle("is-selected", selected);
        card.querySelector("input").checked = selected;
    });

    $("activeModelName").textContent = models[id].name;

    resetResults();
    updateControls();
}

/* ================= THU THẬP & KIỂM TRA 13 ĐẶC TRƯNG ================= */

function getFeatures() {
    clearErrors();

    const features = {};

    for (const [inputName, featureName] of Object.entries(FIELDS)) {
        const input = $(`input-${inputName}`);
        const value = Number(input.value);

        if (input.value.trim() === "" || !Number.isFinite(value)) {
            input.classList.add("is-invalid");
            input.closest(".field").classList.add("has-error");

            $("formAlertText").textContent =
                "Vui lòng nhập đầy đủ các giá trị số hợp lệ.";

            $("formAlert").classList.add("is-visible");

            input.focus();

            return null;
        }

        features[featureName] = value;
    }

    const anomaly = form.querySelector(
        'input[name="abnormal_event"]:checked'
    );

    features.is_event_anomaly = Number(anomaly.value);

    return features;
}

/* ================= HIỂN THỊ 2 ĐẦU RA ĐỘC LẬP ================= */

function renderResults(payload, result) {
    /* 1. Nhánh Regression — chỉ đọc result.regression.aqi */
    const aqi = result.regression.aqi;

    setNeedle(aqi);

    $("aqiValue").textContent =
        Number.isInteger(aqi) ? aqi : aqi.toFixed(2);

    if (aqi < 0 || aqi > 500) {
        $("aqiClampWarning").textContent =
            "Giá trị nằm ngoài thang đo 0–500.";

        $("aqiClampWarning").classList.add("is-visible");
    }

    /* 2. Nhánh Classification — chỉ đọc result.classification.category */
    const category = result.classification.category;
    const [cssClass, badge] = CATEGORY_META[category];

    $("classificationBox").className = `output-box ${cssClass}`;

    $("categoryIconBox").innerHTML = `
        <svg width="24" height="24" viewBox="0 0 24 24"
            fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="10"></circle>
            <path d="m8 12 3 3 5-6"></path>
        </svg>`;

    $("categoryValue").textContent = category;
    $("categoryPill").textContent = badge;
    $("categoryDesc").textContent =
        `Mô hình phân loại mẫu vào mức ${category}.`;

    legends.forEach(item => {
        const matched = item.dataset.level === category;

        item.classList.toggle("is-active", matched);
        item.classList.toggle("is-dimmed", !matched);
    });

    /* Metadata & trạng thái */
    $("metaModel").textContent =
        `Mô hình trả về: ${result.model_name} (${result.inference_time_ms} ms)`;

    $("metaTime").textContent =
        `Cập nhật: ${new Date().toLocaleTimeString("vi-VN")}`;

    /* Cập nhật JSON Inspector cho nhà phát triển tích hợp Python API */
    $("jsonInspector").textContent = JSON.stringify({
        request: payload,
        response: result
    }, null, 2);

    setStatus("is-success", "Hoàn tất");
}

/* ================= XỬ LÝ SỰ KIỆN NÚT ================= */

cards.forEach(card => {
    card.querySelector("input").addEventListener("change", () => {
        selectModel(card.dataset.algo);
    });
});

form.addEventListener("input", () => {
    /* Khi người dùng tự chỉnh số liệu, chuyển sang trạng thái dữ liệu tự nhập */
    clearErrors();
    resetResults();
    $("sampleChip").classList.add("is-hidden");
});

form.addEventListener("submit", async event => {
    event.preventDefault();

    if (!ready || busy) return;

    const features = getFeatures();

    if (!features) return;

    const payload = {
        model: selectedModel,
        features: features
    };

    resetResults();

    busy = true;
    updateControls();

    $("predictBtnText").textContent = "Đang dự đoán...";
    setStatus("is-loading", "Đang xử lý...");

    try {
        const response = await window.pywebview.api.predict(payload);

        if (!response.success) {
            throw new Error(response.error);
        }

        renderResults(payload, response.data);

        notify("Dự đoán thành công!");

    } catch (error) {
        setStatus("is-error", "Lỗi dự đoán");

        $("formAlertText").textContent = error.message;
        $("formAlert").classList.add("is-visible");

        notify(error.message, true);

    } finally {
        busy = false;
        $("predictBtnText").textContent = "Dự đoán";
        updateControls();
    }
});

/* Nạp lần lượt 6 bộ dữ liệu mẫu để tiện kiểm thử toàn bộ 6 mức màu */
$("sampleBtn").addEventListener("click", () => {
    if (busy || samples.length === 0) return;

    const sample = samples[sampleIndex];

    sampleIndex = (sampleIndex + 1) % samples.length;

    clearErrors();
    resetResults();

    Object.entries(FIELDS).forEach(([inputName, featureName]) => {
        $(`input-${inputName}`).value = sample.features[featureName];
    });

    const anomaly = sample.features.is_event_anomaly;

    form.querySelector(
        `input[name="abnormal_event"][value="${anomaly}"]`
    ).checked = true;

    $("sampleChip").textContent = sample.label;
    $("sampleChip").classList.remove("is-hidden");

    notify(`Đã nạp ${sample.label}`);
});

$("resetBtn").addEventListener("click", () => {
    form.reset();

    clearErrors();
    resetResults();

    sampleIndex = 0;

    $("sampleChip").classList.add("is-hidden");

    notify("Đã đặt lại dữ liệu.");
});

/* ================= KHỞI CHẠY LẦN ĐẦU ================= */

async function initialize() {
    try {
        const modelData = await window.pywebview.api.get_models();

        modelData.models.forEach(model => {
            models[model.id] = model;
        });

        const sampleData = await window.pywebview.api.get_samples();

        samples = sampleData.samples;

        ready = true;

        const available = Object.values(models)
            .filter(model => model.available);

        $("modeBadge").className = "pill pill-mode-live";
        $("modeBadge").textContent =
            `${available.length}/3 thuật toán sẵn sàng`;

        if (!models.knn?.available) {
            const knnCard = document.querySelector('[data-algo="knn"]');

            knnCard.querySelector(".algo-desc").textContent =
                "Chưa có mô hình huấn luyện.";
        }

        if (available.length > 0) {
            selectModel(
                models.random_forest?.available
                    ? "random_forest"
                    : available[0].id
            );
        }

    } catch (error) {
        setStatus("is-error", "Lỗi kết nối Python");
        notify(error.message, true);
    }

    updateControls();
}

buildGauge();
resetResults();

$("demoBanner").style.display = "none";
$("modeBadge").textContent = "Đang nạp mô hình...";

document.querySelector(".app-footer").textContent =
    "Đồ án Machine Learning — Dự đoán chất lượng không khí TP.HCM";

updateControls();

window.addEventListener("pywebviewready", initialize, { once: true });