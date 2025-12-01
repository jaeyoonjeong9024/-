// 간단한 Express 서버: Python 추천 엔진을 child_process로 호출한다.
const express = require("express");
const path = require("path");
const { spawn } = require("child_process");

const PORT = process.env.PORT || 60020;
const app = express();

app.use(express.json());
app.use(express.static(path.join(__dirname, "public")));

// Python 실행 헬퍼
function runPython(mode, payload) {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, "..", "ai", "ai_model.py");
    const args = [scriptPath, mode, JSON.stringify(payload)];
    const proc = spawn("python3", args, { stdio: ["ignore", "pipe", "pipe"] });

    let stdout = "";
    let stderr = "";

    proc.stdout.on("data", (data) => {
      stdout += data.toString("utf-8");
    });
    proc.stderr.on("data", (data) => {
      stderr += data.toString("utf-8");
    });

    proc.on("close", (code) => {
      if (code !== 0) {
        console.error("Python 오류", stderr);
        return reject(new Error(stderr || `python exited with code ${code}`));
      }
      try {
        const parsed = JSON.parse(stdout.trim());
        resolve(parsed);
      } catch (err) {
        console.error("JSON 파싱 실패", stdout, err);
        reject(err);
      }
    });
  });
}

app.post("/recommend", async (req, res) => {
  const { query, category, budget_level, location } = req.body || {};
  if (!query) {
    return res.status(400).json({ status: "error", message: "query는 필수입니다." });
  }

  try {
    const result = await runPython("predict", { query, category, budget_level, location });
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ status: "error", message: "추천 중 오류 발생" });
  }
});

app.post("/feedback", async (req, res) => {
  const { restaurant_id, feedback_type, user_context } = req.body || {};
  if (!restaurant_id) {
    return res.status(400).json({ status: "error", message: "restaurant_id는 필수입니다." });
  }

  try {
    const result = await runPython("train", { restaurant_id, feedback_type, user_context });
    res.json(result);
  } catch (err) {
    console.error(err);
    res.status(500).json({ status: "error", message: "피드백 처리 중 오류 발생" });
  }
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
