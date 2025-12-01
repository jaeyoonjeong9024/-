const path = require('path');
const express = require('express');
const { spawn } = require('child_process');

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

const aiScript = path.join(__dirname, '../ai/ai_model.py');

function runModel(mode, payload) {
  return new Promise((resolve, reject) => {
    const args = [aiScript, mode, JSON.stringify(payload)];
    const proc = spawn('python3', args, { stdio: ['ignore', 'pipe', 'pipe'] });

    let output = '';
    let errorOutput = '';

    proc.stdout.on('data', (data) => {
      output += data.toString();
    });

    proc.stderr.on('data', (data) => {
      errorOutput += data.toString();
    });

    proc.on('close', (code) => {
      if (errorOutput) {
        console.error('[ai_model stderr]', errorOutput.trim());
      }
      if (code !== 0) {
        reject(new Error(`ai_model exited with code ${code}`));
        return;
      }
      try {
        const parsed = JSON.parse(output.trim());
        resolve(parsed);
      } catch (err) {
        reject(err);
      }
    });
  });
}

app.post('/api/recommend', async (req, res) => {
  try {
    const result = await runModel('predict', req.body || {});
    res.json(result);
  } catch (err) {
    res.status(500).json({ status: 'error', message: err.message });
  }
});

app.post('/api/feedback', async (req, res) => {
  try {
    const result = await runModel('train', req.body || {});
    res.json(result);
  } catch (err) {
    res.status(500).json({ status: 'error', message: err.message });
  }
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});
