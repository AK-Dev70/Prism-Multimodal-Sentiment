import React, { useState } from "react";
import { createRoot } from "react-dom/client";
const { cases, photos, metrics: m } = window.DATA,
  live = window.LIVE,
  C = m.classes;
const pct = (x) => (x * 100).toFixed(1) + "%",
  top = (a) => a.indexOf(Math.max(...a));
const colors = ["#f68c76", "#b9a2ff", "#67e2c1"];
function Seg({ items, value, set }) {
  return (
    <div className="seg">
      {items.map((x, i) => (
        <button key={x} aria-pressed={value === i} onClick={() => set(i)}>
          {x}
        </button>
      ))}
    </div>
  );
}
function Bar({ title, x, color = "#6559cb" }) {
  return (
    <div className="bar">
      <span>{title}</span>
      <i>
        <b style={{ width: pct(x), background: color }} />
      </i>
      <strong>{pct(x)}</strong>
    </div>
  );
}
function Score({ r }) {
  let i = top(r.scores),
    x = r.scores[i],
    engine = !r.tone
      ? "Image branch"
      : !r.emotions
        ? "RoBERTa caption"
        : "Attention fusion";
  return (
    <section className="hero">
      <div className="score">
        <div>
          <small>{engine}</small>
          <h2 style={{ color: colors[i] }}>{r.label}</h2>
          <span>
            {x < 0.5
              ? "Low separation · review manually"
              : "Highest scoring label"}
          </span>
        </div>
        <div
          className="dial"
          style={{
            background:
              "conic-gradient(" + colors[i] + " " + pct(x) + ",#39394e 0)",
          }}
        >
          <div>
            {pct(x)}
            <small>score</small>
          </div>
        </div>
      </div>
      <div className="scale">
        {C.map((c, j) => (
          <Bar key={c} title={c} x={r.scores[j]} color={colors[j]} />
        ))}
      </div>
    </section>
  );
}
function Signals({ r }) {
  const { tone, branches, conflict } = r;
  return (
    <section className="panel signals">
      <div className="head">
        <h3>Signal comparison</h3>
        {conflict && <span className={"pill " + conflict}>{conflict}</span>}
      </div>
      <div className="strip">
        {[tone, branches[1]].map(
          (x, i) =>
            x && (
              <div key={i}>
                <small>{i ? "Image branch" : "Caption tone"}</small>
                <b>
                  {C[top(x)]} <em>{pct(Math.max(...x))}</em>
                </b>
              </div>
            ),
        )}
        <div>
          <small>Sarcasm score</small>
          <b>{pct(r.sarcasm)}</b>
        </div>
      </div>
      <p>
        {conflict === "Opposite"
          ? "The caption and image point in opposite directions. Check the context before inferring irony."
          : conflict === "Mixed"
            ? "One signal leans neutral. Inspect the separate scores below."
            : conflict
              ? "The caption and image share a top label. Sarcasm can still be present."
              : "Add both inputs to check for conflicting sentiment."}
      </p>
    </section>
  );
}
function Evidence({ r, src }) {
  const max = Math.max(0.000001, ...r.patches.map(Math.abs)),
    wm = Math.max(0.000001, ...r.words.map((v) => Math.abs(v[1])));
  const delta = (v) => (v > 0 ? "+" : "") + (100 * v).toFixed(1) + " pp";
  return (
    <>
      <div className="heading">
        <div>
          <small>Diagnostics</small>
          <h2>Inside the prediction</h2>
        </div>
      </div>
      <div className="twins">
        <section className="panel">
          <h3>Attention weights</h3>
          <p>
            Relative weight given to each input by the fusion head. Weights do
            not establish causation.
          </p>
          <div className="weight">
            {r.weights.map((w, i) => (
              <b key={i} style={{ width: pct(w) }} />
            ))}
          </div>
          <div className="head">
            <b>Text · {pct(r.weights[0])}</b>
            <b>Image · {pct(r.weights[1])}</b>
          </div>
          <hr />
          <h3>Branch ablation</h3>
          <p>
            Run the same trained head with one input masked. Caption tone above
            uses a separate RoBERTa classifier.
          </p>
          {r.branches.map(
            (a, i) =>
              a && (
                <div className="ab" key={i}>
                  <span>{i ? "Image only" : "Text only"}</span>
                  <strong>
                    {C[top(a)]} · {pct(Math.max(...a))}
                  </strong>
                </div>
              ),
          )}
        </section>
        <section className="panel">
          <h3>Visual emotion cues</h3>
          <p>
            CLIP similarity across seven prompt groups. These scores describe
            visual associations, never a person's inner state.
          </p>
          {r.emotions ? (
            Object.entries(r.emotions)
              .sort((a, b) => b[1] - a[1])
              .map(([k, v]) => <Bar key={k} title={k} x={v} />)
          ) : (
            <p>Add an image for this analysis.</p>
          )}
        </section>
      </div>
      <section className="panel space">
        <h3>What changes the {r.label.toLowerCase()} score?</h3>
        <p>
          Each test removes one word or masks one patch in the model’s center
          crop. Values show the original score minus the new score in percentage
          points. <b className="yes">Teal supports</b> the label and{" "}
          <b className="no">coral opposes</b> it.
        </p>
        <div className="impact">
          {r.patches.length > 0 && (
            <div
              className="map"
              style={{ backgroundImage: "url(" + src + ")" }}
            >
              {r.patches.map((v, i) => (
                <span
                  key={i}
                  title={"Patch " + (i + 1) + " · " + delta(v)}
                  style={{
                    background:
                      (v > 0 ? "rgba(0,131,111," : "rgba(197,64,40,") +
                      (0.1 + (0.7 * Math.abs(v)) / max) +
                      ")",
                  }}
                >
                  {delta(v)}
                </span>
              ))}
            </div>
          )}
          <div className="words">
            <small>Word removal · first 12 words</small>
            <div>
              {r.words.map(([word, v], i) => (
                <span
                  key={i}
                  className={v > 0 ? "yes" : "no"}
                  style={{
                    background:
                      (v > 0 ? "rgba(0,170,139," : "rgba(239,100,73,") +
                      (0.06 + (0.19 * Math.abs(v)) / wm) +
                      ")",
                  }}
                >
                  {word} <b>{delta(v)}</b>
                </span>
              ))}
            </div>
            {!r.words.length && (
              <p>Use at least two words to see word contributions.</p>
            )}
            <p>
              Removing a word can change grammar or context. Scores reflect
              model sensitivity to a particular edit.
            </p>
          </div>
        </div>
      </section>
    </>
  );
}
function Evaluation() {
  const [metric, set] = useState(0),
    [model, pick] = useState("Attention fusion");
  const stat = m.models[model],
    s = m.models["Attention fusion"],
    base = m.models["Class prior"];
  return (
    <>
      <div className="heading">
        <div>
          <small>Memotion · held-out split</small>
          <h1>Model evaluation</h1>
        </div>
        <Seg items={["Macro F1", "Accuracy"]} value={metric} set={set} />
      </div>
      <div className="tiles">
        {["Train", "Validation", "Test"].map((x, i) => (
          <section key={x} className="panel">
            <small>{x} pairs</small>
            <h2>{m.counts[i].toLocaleString()}</h2>
            <p>
              {m.distribution[i]
                .map((v, j) => v + " " + C[j].toLowerCase())
                .join(" · ")}
            </p>
          </section>
        ))}
      </div>
      <div className="twins">
        <section className="panel">
          <h3>Sentiment benchmark</h3>
          <p>
            Choose a row to inspect its errors. Macro F1 weights each class
            equally.
          </p>
          {Object.entries(m.models)
            .reverse()
            .map(([k, v]) => (
              <button
                className={"bench " + (k === model ? "chosen" : "")}
                key={k}
                onClick={() => pick(k)}
              >
                <Bar title={k} x={metric ? v.accuracy : v.macro} />
              </button>
            ))}
        </section>
        <section className="panel">
          <h3>{model} · confusion matrix</h3>
          <p>Rows show actual labels. Columns show predictions.</p>
          <table>
            <thead>
              <tr>
                <th>Actual ↓</th>
                {C.map((c) => (
                  <th key={c}>{c}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {stat.matrix.map((row, i) => (
                <tr key={i}>
                  <th>{C[i]}</th>
                  {row.map((n, j) => (
                    <td
                      key={j}
                      style={{
                        background:
                          "rgba(110,90,230," +
                          (0.05 + (0.5 * n) / Math.max(...stat.matrix.flat())) +
                          ")",
                      }}
                    >
                      {n}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p>Per-class F1</p>
          {C.map((c, j) => (
            <Bar key={c} title={c} x={stat.f1[j]} />
          ))}
        </section>
      </div>
      <section className="panel space">
        <h3>How to read the benchmark</h3>
        <p>
          Fusion scores {pct(s.macro)} macro F1 and {pct(s.accuracy)} accuracy.
          Always predicting positive yields {pct(base.macro)} macro F1 and{" "}
          {pct(base.accuracy)} accuracy. Negative cases remain difficult. Check
          the matrix before interpreting a high score.
        </p>
        <p>
          The separate sarcasm head scores {pct(m.sarcasm.macro)} macro F1 and{" "}
          {pct(m.sarcasm.accuracy)} accuracy. The majority baseline scores{" "}
          {pct(m.sarcasm_prior.macro)} and {pct(m.sarcasm_prior.accuracy)}{" "}
          respectively. The seven visual prompts have no emotion labels in this
          benchmark.
        </p>
        <p>
          Probes are class-balanced logistic regressions. Text only and Image
          only mask one input at inference. Early fusion concatenates both
          feature sets. Scores use the same held-out split. See the model card
          for data filtering and limitations.
        </p>
      </section>
    </>
  );
}
function App() {
  const [tab, change] = useState(0),
    [idx, select] = useState(0),
    [mode, switchMode] = useState(0),
    [text, edit] = useState(cases[0].caption),
    [src, photo] = useState(photos[cases[0].file]),
    [result, score] = useState(cases[0].both),
    [busy, wait] = useState(false),
    [err, error] = useState(""),
    [custom, mark] = useState(false);
  const caption = mode === 2 ? "" : text,
    image = mode === 1 ? "" : src;
  const c = cases[idx],
    r = live ? result : c[["both", "text", "image"][mode]];
  function choose(i, k) {
    let d = cases[i];
    select(i);
    switchMode(k);
    edit(d.caption);
    photo(photos[d.file]);
    score(d[["both", "text", "image"][k]]);
    mark(false);
    error("");
  }
  function changeMode(k) {
    if (!custom) {
      choose(idx, k);
      return;
    }
    switchMode(k);
    score(null);
    error("");
  }
  function upload(f) {
    if (!f) return;
    if (!["image/jpeg", "image/png", "image/webp"].includes(f.type)) {
      error("Choose a JPEG, PNG or WebP image.");
      return;
    }
    if (f.size > 6 * 1024 * 1024) {
      error("Choose an image under 6 MiB.");
      return;
    }
    let reader = new FileReader();
    wait(true);
    reader.onerror = () => {
      error("Could not load file.");
      wait(false);
    };
    reader.onload = () => {
      wait(false);
      photo(reader.result);
      score(null);
      mark(true);
      error("");
    };
    reader.readAsDataURL(f);
  }
  async function run() {
    wait(true);
    error("");
    try {
      let body = new FormData();
      body.append("text", caption);
      body.append("explain", "true");
      if (image)
        body.append("image", await (await fetch(image)).blob(), "image");
      let res = await fetch("/api/analyze", { method: "POST", body }),
        data = await res.json();
      if (!res.ok)
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Check the input format.",
        );
      score(data);
    } catch (e) {
      error(e.message);
    } finally {
      wait(false);
    }
  }
  function save() {
    let a = document.createElement("a");
    a.href = URL.createObjectURL(
      new Blob([JSON.stringify(tab ? m : { caption, analysis: r }, null, 2)], {
        type: "application/json",
      }),
    );
    a.download = tab ? "prism-benchmark.json" : "prism-analysis.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  return (
    <>
      <header>
        <div className="wrap nav">
          <div className="logo">
            <svg viewBox="0 0 40 40" width="36" aria-hidden="true">
              <path fill="#6f60e7" d="M20 2 1 36h12L26 13Z" />
              <path fill="#2ebab0" d="m28 17-6 11 5 8h12Z" />
              <path fill="#f18364" d="m20 31-3 5h6Z" />
            </svg>
            Prism
          </div>
          <nav>
            {["Studio", "Evaluation"].map((t, i) => (
              <button
                key={t}
                aria-pressed={tab === i}
                onClick={() => change(i)}
              >
                {t}
              </button>
            ))}
          </nav>
          <span className="badge">
            <i />
            {live ? "Local inference" : "Offline preview"}
          </span>
        </div>
      </header>
      <main className="wrap">
        <div className="top">
          <button className="export" disabled={!tab && !r} onClick={save}>
            ↓ &nbsp; Export JSON
          </button>
        </div>
        {tab ? (
          <Evaluation />
        ) : (
          <>
            <div className="heading">
              <div>
                <small>Multimodal analysis</small>
                <h1>Sentiment studio</h1>
              </div>
            </div>
            <div className="studio">
              <section className="panel form" inert={busy ? "" : undefined}>
                <div className="head">
                  <h3>Input</h3>
                  <Seg
                    items={["Both", "Text", "Image"]}
                    value={mode}
                    set={changeMode}
                  />
                </div>
                <label className="case">
                  <span>Example</span>
                  <select
                    aria-label="Example"
                    value={idx}
                    onChange={(e) => choose(+e.target.value, mode)}
                  >
                    {cases.map((v, i) => (
                      <option key={i} value={i}>
                        {String(i + 1).padStart(2, "0")} &nbsp; {v.name}
                      </option>
                    ))}
                  </select>
                </label>
                {mode !== 1 && (
                  <div className="photo">
                    {src && <img src={src} alt="Selected visual input" />}
                    {live && (
                      <label className="upload">
                        Change image
                        <input
                          aria-label="Upload image"
                          type="file"
                          accept="image/png,image/jpeg,image/webp"
                          onChange={(e) => upload(e.target.files[0])}
                        />
                      </label>
                    )}
                  </div>
                )}
                {mode !== 2 && (
                  <label className="caption">
                    <small>Caption</small>
                    <textarea
                      aria-label="Caption"
                      rows="3"
                      readOnly={!live}
                      maxLength="600"
                      value={text}
                      onChange={(e) => {
                        edit(e.target.value);
                        mark(true);
                        score(null);
                      }}
                    />
                  </label>
                )}
                {live && (
                  <p>
                    {custom
                      ? "Your input · processed on this computer"
                      : "Example loaded · click Analyze to run it locally"}
                  </p>
                )}
                {live ? (
                  <button
                    className="primary"
                    onClick={run}
                    disabled={busy || (!caption.trim() && !image)}
                  >
                    {busy ? "Analyzing…" : "Analyze input →"}
                  </button>
                ) : (
                  <p>
                    Explore six recorded examples. Run the local app to analyze
                    your own images and captions.
                  </p>
                )}
                {err && (
                  <p role="alert" className="no">
                    {err}
                  </p>
                )}
                {r?.truncated && (
                  <p>Long caption truncated by the tokenizer.</p>
                )}
              </section>
              {r ? (
                <div className="results">
                  <Score r={r} />
                  <Signals r={r} />
                </div>
              ) : (
                <section className="panel empty">
                  <h2>
                    {busy ? "Testing words and patches…" : "Ready to analyze"}
                  </h2>
                  <p>
                    {busy
                      ? "Keep this tab open."
                      : "Run the model to update the results."}
                  </p>
                </section>
              )}
            </div>
            {r && <Evidence r={r} src={src} />}
          </>
        )}
        <footer>
          Prism &nbsp; / &nbsp; Research prototype · English captions · Scores
          are experimental{" "}
          <span>{live ? "Local processing" : "Recorded examples"}</span>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")).render(<App />);
