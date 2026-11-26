import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";

type ApiDetection = {
  class_id: number;
  class_name: string;
  confidence: number;
  bbox_xyxy: number[];
};

type ApiResponse = {
  request_id: string;
  model: string;
  image: {
    width: number;
    height: number;
  };
  summary: {
    fire: number;
    smoke: number;
    total: number;
  };
  detections: ApiDetection[];
  inference_time_ms: number;
  annotated_image_url: string;
};

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

function App() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState("");
  const [error, setError] = useState("");
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const [apiReady, setApiReady] = useState(false);
  const [apiChecking, setApiChecking] = useState(true);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const [result, setResult] = useState<ApiResponse | null>(null);
  const [resultImageUrl, setResultImageUrl] = useState("");
  const [apiError, setApiError] = useState("");

  useEffect(() => {
    if (!preview) return;
    return () => URL.revokeObjectURL(preview);
  }, [preview]);

  function selectImage(image?: File) {
    if (!image) return;

    setError("");

    if (!["image/jpeg", "image/png", "image/webp"].includes(image.type)) {
      setError("صيغة الصورة غير مدعومة. استخدم JPG أو PNG أو WEBP.");
      return;
    }

    if (image.size > 10 * 1024 * 1024) {
      setError("حجم الصورة يتجاوز الحد المسموح وهو 10 ميجابايت.");
      return;
    }

    setResult(null);
    setResultImageUrl("");
    setApiError("");

    setFile(image);
    setPreview(URL.createObjectURL(image));
  }

  function onChange(event: ChangeEvent<HTMLInputElement>) {
    selectImage(event.target.files?.[0]);
    event.target.value = "";
  }

  function onDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    selectImage(event.dataTransfer.files?.[0]);
  }

  function removeImage() {
    setFile(null);
    setPreview("");
    setError("");
    setApiError("");
    setResult(null);
    setResultImageUrl("");
  }

  // Check actual Backend availability.
  useEffect(() => {
    const controller = new AbortController();

    async function checkBackend() {
      try {
        const response = await fetch(
          `${API_BASE_URL}/api/v1/health`,
          { signal: controller.signal }
        );

        if (!response.ok) {
          throw new Error("Backend health check failed.");
        }

        const data = await response.json();

        setApiReady(
          data.status === "ready" &&
          data.model_ready === true
        );

      } catch {
        if (!controller.signal.aborted) {
          setApiReady(false);
        }
      } finally {
        if (!controller.signal.aborted) {
          setApiChecking(false);
        }
      }
    }

    checkBackend();

    return () => controller.abort();
  }, []);

  // Send image to the real AI Backend.
  async function analyzeImage() {
    if (!file || !apiReady || isAnalyzing) return;

    setIsAnalyzing(true);
    setApiError("");
    setResult(null);
    setResultImageUrl("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(
        `${API_BASE_URL}/api/v1/detect`,
        {
          method: "POST",
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || `HTTP Error ${response.status}`
        );
      }

      const payload = data as ApiResponse;

      setResult(payload);

      setResultImageUrl(
        `${API_BASE_URL}${payload.annotated_image_url}`
      );

    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : "تعذر الاتصال بخدمة الكشف."
      );

    } finally {
      setIsAnalyzing(false);
    }
  }

  return (
    <div className="app" dir="rtl">

      {/* HEADER */}
      <header className="header">
        <a className="brand" href="#home">
          <span className="brand-icon">🔥</span>
          <span>FireGuard<span className="brand-ai">AI</span></span>
        </a>

        <nav className="nav">
          <a href="#home">الرئيسية</a>
          <a href="#studio">استوديو الكشف</a>
          <a href="#results">نتائج الاختبار</a>
          <a href="#model">النموذج</a>
          <a href="#about">عن المشروع</a>
        </nav>

        <div className={`header-status ${apiReady ? "api-online" : "api-offline"}`}>
          <span className={`status-light ${apiReady ? "online" : "offline"}`}></span>
          {apiChecking
            ? "جارٍ فحص اتصال الخادم..."
            : apiReady
              ? "محرك الكشف متصل وجاهز"
              : "خادم الكشف غير متصل"}
        </div>
      </header>

      <main>

        {/* HERO */}
        <section className="hero section" id="home">

          <div className="hero-content">
            <div className="eyebrow">
              <span className="eyebrow-line"></span>
              نظام ذكي لمراقبة الحرائق والدخان
            </div>

            <h1>
              اكتشف الحريق
              <span> قبل أن ينتشر.</span>
            </h1>

            <p>
              منصة FireGuardAI تستخدم الذكاء الاصطناعي والرؤية الحاسوبية
              لتحليل الصور وتحديد مناطق الحرائق والدخان تلقائياً،
              مع تحديد مواقعها ودرجات الثقة.
            </p>

            <div className="hero-actions">
              <a href="#studio" className="btn-primary">
                ابدأ تحليل صورة <span>←</span>
              </a>

              <a href="#results" className="btn-outline">
                مشاهدة نتائج اختبار حقيقي
              </a>
            </div>

            <div className="hero-meta">
              <span className="meta-dot"></span>
              YOLO26n
              <span className="meta-separator">|</span>
              Computer Vision
              <span className="meta-separator">|</span>
              ONNX Runtime
            </div>
          </div>

          <div className="hero-image-card">
            <img
              src="/images/fire-test.webp"
              alt="صورة اختبار حريق غابات ودخان"
            />

            <div className="image-overlay"></div>

            <div className="image-top-tag">
              <span className="status-light"></span>
              صورة اختبار فعلية
            </div>

            <div className="image-bottom-info">
              <span>تحليل صور الحرائق</span>
              <strong>Fire & Smoke Detection</strong>
            </div>
          </div>
        </section>

        {/* VERIFIED MODEL DATA */}
        <section className="metrics section">
          <article className="metric">
            <span>معمارية النموذج</span>
            <strong>YOLO26n</strong>
            <small>Object Detection</small>
          </article>

          <article className="metric">
            <span>فئات الاكتشاف</span>
            <strong>02</strong>
            <small>Fire & Smoke</small>
          </article>

          <article className="metric">
            <span>دقة الإدخال</span>
            <strong>640 × 640</strong>
            <small>Input Resolution</small>
          </article>

          <article className="metric">
            <span>حجم نموذج التشغيل</span>
            <strong>9.36 MB</strong>
            <small>ONNX Model</small>
          </article>
        </section>

        {/* DETECTION STUDIO */}
        <section className="section studio" id="studio">

          <div className="section-heading">
            <div>
              <span className="section-kicker">منصة التحليل</span>
              <h2>استوديو الكشف</h2>
              <p>ارفع صورة من جهازك لمعاينتها وتجهيزها للتحليل.</p>
            </div>

            <span className="section-number">01 / Detection</span>
          </div>

          <div className="studio-layout">

            <div className="panel upload-panel">
              <div className="panel-heading">
                <div>
                  <span className="panel-number">01</span>
                  <h3>إدخال الصورة</h3>
                </div>
                <span className="panel-tag">IMAGE INPUT</span>
              </div>

              <input
                ref={inputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                hidden
                onChange={onChange}
              />

              <div
                className={`drop-area ${dragging ? "dragging" : ""}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragging(true);
                }}
                onDragLeave={() => setDragging(false)}
                onDrop={onDrop}
                onClick={() => inputRef.current?.click()}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    inputRef.current?.click();
                  }
                }}
              >
                {preview ? (
                  <img className="user-preview" src={preview} alt="معاينة الصورة المختارة" />
                ) : (
                  <>
                    <span className="upload-symbol">↥</span>
                    <strong>اسحب الصورة وأفلتها هنا</strong>
                    <span>أو اختر صورة من جهازك</span>
                    <span className="browse-button">اختيار صورة</span>
                    <small>JPG · PNG · WEBP — الحد الأقصى 10 MB</small>
                  </>
                )}
              </div>

              {error && <div className="error">{error}</div>}

              {file && (
                <div className="selected-file">
                  <span className="file-icon">IMG</span>
                  <div className="file-details">
                    <strong>{file.name}</strong>
                    <small>{(file.size / 1024).toFixed(1)} KB</small>
                  </div>
                  <button className="remove-button" onClick={removeImage}>
                    إزالة
                  </button>
                </div>
              )}

              <div className="upload-note">
                <span>ⓘ</span>
                رفع الصور والمعاينة متاحان. سيتم تفعيل التحليل من هذه
                الواجهة بعد ربط Backend API.
              </div>
            </div>

            <div className="panel output-panel">
              <div className="panel-heading">
                <div>
                  <span className="panel-number">02</span>
                  <h3>نتائج التحليل</h3>
                </div>

                <span className={`pending-tag ${result ? "result-ready" : ""}`}>
                  {result ? "اكتمل الكشف" : apiReady ? "جاهز للتحليل" : "بانتظار الخادم"}
                </span>
              </div>

              {result ? (
                <div className="live-result">

                  <img
                    className="live-result-image"
                    src={resultImageUrl}
                    alt="نتيجة اكتشاف الحريق والدخان"
                  />

                  <div className="live-result-stats">
                    <article>
                      <span>اكتشافات الحريق</span>
                      <strong className="live-fire">
                        {result.summary.fire}
                      </strong>
                    </article>

                    <article>
                      <span>اكتشافات الدخان</span>
                      <strong className="live-smoke">
                        {result.summary.smoke}
                      </strong>
                    </article>

                    <article>
                      <span>إجمالي الاكتشافات</span>
                      <strong>{result.summary.total}</strong>
                    </article>

                    <article>
                      <span>زمن الاستدلال</span>
                      <strong>
                        {result.inference_time_ms}
                        <small> ms</small>
                      </strong>
                    </article>
                  </div>

                  <h4 className="live-details-title">
                    تفاصيل الاكتشافات
                  </h4>

                  {result.detections.length > 0 ? (
                    <div className="live-detections">
                      {result.detections.map((item, index) => (
                        <div className="live-detection-row" key={index}>
                          <strong className={
                            item.class_name === "fire"
                              ? "live-fire"
                              : "live-smoke"
                          }>
                            {item.class_name === "fire" ? "حريق" : "دخان"}
                          </strong>

                          <span>
                            {(item.confidence * 100).toFixed(2)}%
                          </span>

                          <small dir="ltr">
                            {item.bbox_xyxy.map(
                              value => Number(value).toFixed(0)
                            ).join(", ")}
                          </small>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="no-detections">
                      لم يتم اكتشاف حريق أو دخان في هذه الصورة.
                    </p>
                  )}

                  <div className="live-request-info">
                    Request ID: {result.request_id}
                  </div>

                </div>
              ) : (
                <div className="empty-results">
                  <div className="scan-icon">
                    <span>AI</span>
                  </div>

                  <strong>
                    {isAnalyzing
                      ? "جارٍ تحليل الصورة..."
                      : "لا توجد عملية تحليل جديدة"}
                  </strong>

                  <p>
                    {isAnalyzing
                      ? "يرجى الانتظار حتى ينتهي النموذج من تحليل الصورة."
                      : "ارفع صورة ثم اضغط بدء الكشف للحصول على نتائج النموذج الفعلية."}
                  </p>
                </div>
              )}

              {apiError && (
                <div className="api-error" role="alert">
                  {apiError}
                </div>
              )}

              <button
                className="analyze-button"
                disabled={!file || !apiReady || isAnalyzing}
                onClick={analyzeImage}
              >
                {isAnalyzing
                  ? "جارٍ تحليل الصورة..."
                  : !apiReady
                    ? "خدمة الكشف غير متصلة"
                    : !file
                      ? "اختر صورة أولاً"
                      : "بدء الكشف عن الحريق والدخان"}
              </button>

              <small className="api-caption">
                يتم إرسال الصورة إلى نموذج FireGuardAI الحقيقي عبر FastAPI.
              </small>
            </div>

          </div>
        </section>

        {/* REAL TEST RESULTS */}
        <section className="section results-section" id="results">

          <div className="section-heading">
            <div>
              <span className="section-kicker">اختبار موثق</span>
              <h2>نتائج تشغيل FireGuardAI</h2>
              <p>نتائج فعلية من تجربة النموذج على جهاز Windows.</p>
            </div>

            <span className="verified-tag">اختبار محلي ناجح</span>
          </div>

          <div className="results-layout">

            <div className="result-image">
              <img
                src="/images/fireguard-result.jpg"
                alt="نتائج كشف FireGuardAI الفعلية"
              />
              <span className="image-caption">
                الصورة الناتجة من تشغيل ONNX Runtime
              </span>
            </div>

            <div className="result-details">
              <div className="result-status">
                <span className="success-dot"></span>
                تم تنفيذ الاستدلال بنجاح
              </div>

              <div className="result-stat-grid">
                <article>
                  <span>اكتشافات الحريق</span>
                  <strong className="fire-value">2</strong>
                </article>

                <article>
                  <span>اكتشافات الدخان</span>
                  <strong className="smoke-value">1</strong>
                </article>

                <article>
                  <span>إجمالي الاكتشافات</span>
                  <strong>3</strong>
                </article>

                <article>
                  <span>زمن هذه التجربة</span>
                  <strong>42.18 <small>ms</small></strong>
                </article>
              </div>

              <h3>تفاصيل الاكتشافات</h3>

              <div className="detection-table">
                <div className="table-head">
                  <span>الفئة</span>
                  <span>درجة الثقة</span>
                  <span>المعرف</span>
                </div>

                <div className="table-row">
                  <span className="fire-label">● حريق</span>
                  <strong>42.3215%</strong>
                  <span>01</span>
                </div>

                <div className="table-row">
                  <span className="fire-label">● حريق</span>
                  <strong>40.5078%</strong>
                  <span>02</span>
                </div>

                <div className="table-row">
                  <span className="smoke-label">● دخان</span>
                  <strong>36.0861%</strong>
                  <span>03</span>
                </div>
              </div>

              <p className="measurement-note">
                هذه القيم ناتجة عن صورة اختبار واحدة باستخدام ONNX Runtime
                على CPU، وليست قياساً شاملاً لأداء النموذج.
              </p>
            </div>
          </div>
        </section>

        {/* MODEL INFORMATION */}
        <section className="section model-section" id="model">

          <div className="section-heading">
            <div>
              <span className="section-kicker">المواصفات التقنية</span>
              <h2>معلومات النموذج</h2>
              <p>الخصائص التقنية للنموذج المستخدم في التطبيق.</p>
            </div>
          </div>

          <div className="spec-grid">

            <article className="spec-card">
              <span>01</span>
              <small>اسم النموذج</small>
              <strong>YOLO26n</strong>
            </article>

            <article className="spec-card">
              <span>02</span>
              <small>عدد الفئات</small>
              <strong>2 Classes</strong>
            </article>

            <article className="spec-card">
              <span>03</span>
              <small>حجم الإدخال</small>
              <strong>640 × 640</strong>
            </article>

            <article className="spec-card">
              <span>04</span>
              <small>صيغة النموذج</small>
              <strong>ONNX</strong>
            </article>

            <article className="spec-card">
              <span>05</span>
              <small>محرك التشغيل المحلي</small>
              <strong>ONNX Runtime</strong>
            </article>

            <article className="spec-card">
              <span>06</span>
              <small>بيئة الاختبار</small>
              <strong>Windows CPU</strong>
            </article>

            <article className="spec-card">
              <span>07</span>
              <small>حجم ملف التشغيل</small>
              <strong>9.36 MB</strong>
            </article>

            <article className="spec-card">
              <span>08</span>
              <small>تقنيات الرؤية الحاسوبية</small>
              <strong>OpenCV</strong>
            </article>

          </div>
        </section>

        {/* HOW IT WORKS */}
        <section className="section workflow-section" id="about">

          <div className="section-heading">
            <div>
              <span className="section-kicker">آلية العمل</span>
              <h2>كيف يعمل FireGuardAI؟</h2>
              <p>المسار التقني لمعالجة الصور وإنتاج نتائج الكشف.</p>
            </div>
          </div>

          <div className="workflow-grid">

            <article className="workflow-card">
              <span className="workflow-number">01</span>
              <span className="workflow-icon">▧</span>
              <h3>استقبال الصورة</h3>
              <p>تحميل الصورة والتحقق من سلامتها وصيغتها.</p>
            </article>

            <article className="workflow-card">
              <span className="workflow-number">02</span>
              <span className="workflow-icon">◈</span>
              <h3>المعالجة البصرية</h3>
              <p>تهيئة الصورة وإرسالها إلى نموذج YOLO26n.</p>
            </article>

            <article className="workflow-card">
              <span className="workflow-number">03</span>
              <span className="workflow-icon">⌖</span>
              <h3>اكتشاف الأجسام</h3>
              <p>تحديد فئات الحريق والدخان ومواقعها.</p>
            </article>

            <article className="workflow-card">
              <span className="workflow-number">04</span>
              <span className="workflow-icon">▤</span>
              <h3>عرض النتائج</h3>
              <p>إظهار درجات الثقة ومربعات الإحاطة والصورة الناتجة.</p>
            </article>

          </div>
        </section>

        {/* DEVELOPER */}
        <section className="section developer-section">
          <div className="developer-card">
            <div className="developer-avatar">MA</div>

            <div className="developer-info">
              <span className="section-kicker">مطور المشروع</span>
              <h2>محمد أمين جعفر</h2>
              <p>تطوير نظام FireGuardAI للكشف عن الحرائق والدخان بالذكاء الاصطناعي.</p>
            </div>

            <div className="developer-project">
              <span>PROJECT</span>
              <strong>FireGuardAI</strong>
            </div>
          </div>
        </section>

        {/* SAFETY DISCLAIMER */}
        <section className="section disclaimer">
          <span className="warning-icon">!</span>
          <div>
            <strong>تنبيه متعلق بالسلامة</strong>
            <p>
              FireGuardAI أداة مساعدة وتجريبية للكشف والتحليل البصري،
              ولا تمثل نظام إنذار حريق معتمداً. يجب عدم استخدامها بديلاً
              عن معدات السلامة أو إجراءات الطوارئ أو أنظمة الإنذار
              والاستجابة المهنية المعتمدة.
            </p>
          </div>
        </section>

      </main>

      <footer className="footer">
        <div className="footer-inner">
          <a className="brand" href="#home">
            🔥 FireGuard<span className="brand-ai">AI</span>
          </a>
          <span>نظام ذكي لاكتشاف الحرائق والدخان</span>
          <span>© 2026 FireGuardAI</span>
        </div>
      </footer>

    </div>
  );
}

export default App;


