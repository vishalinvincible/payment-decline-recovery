// Confirms the in-browser tree scorer in docs/index.html matches scikit-learn's predictions.
// Run: node tests/check_js_parity.js   (needs reports/reference.json from train_final.py)
const fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..');
const MODEL = JSON.parse(fs.readFileSync(path.join(root, 'docs/model.json')));
const ref = JSON.parse(fs.readFileSync(path.join(root, 'reports/reference.json')));
const html = fs.readFileSync(path.join(root, 'docs/index.html'), 'utf8');
const src = html.match(/function predictProb[\s\S]*?\n}\nfunction features/)[0].replace(/function features$/, '');
const predictProb = new Function('MODEL', src + '; return predictProb;')(MODEL);
let worst = 0;
ref.X.forEach((x, i) => { worst = Math.max(worst, Math.abs(predictProb(x) - ref.p[i])); });
console.log('rows checked:', ref.X.length, ' max abs difference:', worst);
if (!(worst < 1e-9)) { console.error('PARITY FAILED'); process.exit(1); }
console.log('PARITY OK');
