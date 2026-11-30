// Builds report/slides.pptx (9 slides) from report/summary.json. Run from the project root: node tools/build_slides.js
const pptxgen = require('pptxgenjs');                                   // slide library
const fs = require('fs'), path = require('path');                       // reading the summary, paths
const S = JSON.parse(fs.readFileSync('report/summary.json', 'utf8'));   // key numbers written by build_report.py
const THEME = { name: 'Edge LLM', headFontFace: 'Cambria', bodyFontFace: 'Calibri',
  colors: { dk1: '1B2A30', lt1: 'FFFFFF', dk2: '0B3C49', lt2: 'EEF3F5', accent1: '0B3C49', accent2: 'E4572E',
            accent3: '2E86AB', accent4: '76B041', accent5: '6D2E46', accent6: '8A9BA3', hlink: '2E86AB', folHlink: '6D2E46' } };  // deep teal with an orange accent
const pres = new pptxgen(); pres.layout = 'LAYOUT_16x9'; pres.theme = { headFontFace: 'Cambria', bodyFontFace: 'Calibri' };  // 10 x 5.625 in canvas
const C = pres.SchemeColor;                                             // theme colour references

pres.defineSlideMaster({ title: 'DARK', background: { color: '0B3C49' },  // title and closing slides
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.6, y: 1.6, w: 8.8, h: 1.2, fontSize: 40, bold: true, color: 'FFFFFF' }, text: '' } },
            { placeholder: { options: { name: 'body', type: 'body', x: 0.6, y: 2.9, w: 8.8, h: 1.4, fontSize: 18, color: 'CFE3EA' }, text: '' } }] });
pres.defineSlideMaster({ title: 'CONTENT', background: { color: 'FFFFFF' },  // every content slide
  objects: [{ placeholder: { options: { name: 'title', type: 'title', x: 0.5, y: 0.3, w: 9, h: 0.8, fontSize: 32, bold: true, color: '0B3C49' }, text: '' } }],
  slideNumber: { x: 9.2, y: 5.2, fontSize: 10, color: '8A9BA3' } });

function card(s, x, y, w, h, big, label, color) {                       // stat callout: big number above a small label
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, fill: { color: 'EEF3F5' }, line: { color: 'EEF3F5' }, rectRadius: 0.1, objectName: 'card' });
  s.addText(big, { x, y: y + 0.15, w, h: h * 0.55, fontSize: 30, bold: true, color, align: 'center', isTextBox: true });
  s.addText(label, { x: x + 0.1, y: y + h * 0.6, w: w - 0.2, h: h * 0.35, fontSize: 13, color: '1B2A30', align: 'center', isTextBox: true });
}
function table(s, rows, header, y, w) {                                 // simple styled table
  const head = header.map(t => ({ text: t, options: { bold: true, color: 'FFFFFF', fill: { color: '0B3C49' } } }));  // header row
  s.addTable([head, ...rows.map(r => r.map(t => ({ text: String(t), options: { color: String(t).startsWith('pending') ? '8A9BA3' : '1B2A30' } })))],
    { x: 0.5, y, w: w || 9, fontSize: 14, border: { type: 'solid', color: 'D5DEE2', pt: 1 }, rowH: 0.38 });  // pending cells in grey
}

let s = pres.addSlide({ masterName: 'DARK' });                          // 1. title
s.addText('Meeting intelligence on a laptop', { placeholder: 'title' });
s.addText('An offline edge LLM system, and what going local costs\nEECE 490 · Hadi Al Shmaissani and Carla Jaffal', { placeholder: 'body' });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 2. the privacy problem
s.addText('Meeting data must stay in the building', { placeholder: 'title' });
[['Salaries and offers', 'Hiring meetings and signed offer letters'], ['Security plans', 'Encryption deadlines, VPN changes, incident drills'],
 ['Client contracts', 'Payments, uptime commitments, penalties']].forEach(([h, d], i) => {
  card(s, 0.5 + i * 3.05, 1.5, 2.85, 2.2, h, d, '0B3C49'); });
s.addText('A cloud assistant would see all of it. This system runs Qwen2.5 locally and answers only from the private archive.',
  { x: 0.5, y: 4.1, w: 9, h: 0.8, fontSize: 16, color: '1B2A30', isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 3. pipeline
s.addText('From recording or paper to a cited answer', { placeholder: 'title' });
s.addImage({ path: 'report/figures/architecture.png', x: 0.5, y: 1.2, w: 9, h: 2.9, altText: 'Pipeline diagram' });
s.addText('Whisper and EasyOCR capture text, chunks are indexed, a router picks the 3B or 7B model, and every fact carries a [doc:page] tag.',
  { x: 0.5, y: 4.3, w: 9, h: 0.7, fontSize: 15, color: '1B2A30', isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 4. corpus and capture
s.addText('Corpus: 6 meetings, 40 documents, 5 scans', { placeholder: 'title' });
card(s, 0.5, 1.4, 2.8, 1.7, S.chunks, 'chunks in the index', '0B3C49');
card(s, 3.6, 1.4, 2.8, 1.7, 'x' + S.ratio_ar, 'Arabic tokens per English token', 'E4572E');
card(s, 6.7, 1.4, 2.8, 1.7, 'x' + S.ratio_fr, 'French tokens per English token', 'E4572E');
s.addText([{ text: '60 checkable facts, 20 per language, each tied to its exact source sentence', options: { bullet: true, breakLine: true } },
  { text: '20 unanswerable questions test whether the model admits it does not know', options: { bullet: true, breakLine: true } },
  { text: 'Non-English text fills the context window faster, leaving room for fewer chunks', options: { bullet: true } }],
  { x: 0.5, y: 3.4, w: 9, h: 1.5, fontSize: 15, color: '1B2A30', paraSpaceAfter: 6, isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 5. retrieval
s.addText('Retrieval finds the answer passage', { placeholder: 'title' });
const tf = S.recall[0].slice(1).map(Number);                            // TF-IDF Recall@1, 3, 5
s.addChart(pres.charts.BAR, [{ name: 'TF-IDF', labels: ['Recall@1', 'Recall@3', 'Recall@5'], values: tf }],
  { x: 0.5, y: 1.2, w: 5, h: 3.6, barDir: 'col', chartColors: ['2E86AB'], showValue: true, dataLabelPosition: 'outEnd', dataLabelFormatCode: '0%',
    valAxisMaxVal: 1, valAxisLabelFormatCode: '0%', showLegend: false, valGridLine: { color: 'D5DEE2', size: 0.5 }, catGridLine: { style: 'none' },
    showTitle: true, title: 'TF-IDF on the 60 facts', titleFontSize: 14, catAxisLabelFontFace: '+mn-lt', valAxisLabelFontFace: '+mn-lt', dataLabelFontFace: '+mn-lt' });
s.addText([{ text: 'Dense (e5) and hybrid: ' + S.recall[1][3] + ', ' + S.recall[2][3], options: { bullet: true, breakLine: true } },
  { text: 'Questions share words with their source, so keyword search is near its ceiling here', options: { bullet: true, breakLine: true } },
  { text: 'Cross-validation kept recall while cutting the prompt context to about a third', options: { bullet: true } }],
  { x: 5.8, y: 1.4, w: 3.7, h: 3.2, fontSize: 15, color: '1B2A30', paraSpaceAfter: 8, isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 6. security
s.addText('Security: confidential data stays hidden', { placeholder: 'title' });
card(s, 0.5, 1.4, 2.1, 1.8, S.svm_recall, 'confidential recall (unseen documents)', '0B3C49');
card(s, 2.8, 1.4, 2.1, 1.8, S.svm_auc, 'SVM ROC AUC', '0B3C49');
card(s, 5.1, 1.4, 2.1, 1.8, S.guard_attacks, 'attack prompts blocked', 'E4572E');
card(s, 7.4, 1.4, 2.1, 1.8, S.leaks, 'confidential chunks shown to staff', '76B041');
s.addText('The guard also blocked ' + S.guard_normal + ' of normal queries: the detector features are a stand-in until e5 runs in Colab. Every login and question is written to the audit log.',
  { x: 0.5, y: 3.6, w: 9, h: 1.0, fontSize: 15, color: '1B2A30', isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 7. live demo
s.addText('Live demo, Wi-Fi off', { placeholder: 'title' });
['Ask with citations', 'Meeting to minutes and Excel', 'Read a scan', 'Translate', 'Browse topics', 'Audit log'].forEach((t, i) => {
  const x = 0.5 + (i % 3) * 3.05, y = 1.4 + Math.floor(i / 3) * 1.6;    // 3 x 2 grid
  s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w: 2.85, h: 1.35, fill: { color: i % 2 ? 'EEF3F5' : 'DCEBF0' }, line: { color: 'FFFFFF' }, rectRadius: 0.1, objectName: 'tab' });
  s.addText(t, { x, y, w: 2.85, h: 1.35, fontSize: 17, bold: true, color: '0B3C49', align: 'center', valign: 'middle', isTextBox: true }); });
s.addText('Served over the local network and opened from two other devices.', { x: 0.5, y: 4.7, w: 9, h: 0.5, fontSize: 14, color: '1B2A30', isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 8. local versus cloud
s.addText('Local versus cloud accuracy', { placeholder: 'title' });
table(s, S.local_vs_cloud, ['System', 'Accuracy on 60 facts'], 1.3, 9);
s.addText('Question only shows why retrieval is needed; same chunks isolates the price of the local model.',
  { x: 0.5, y: 3.6, w: 9, h: 0.8, fontSize: 15, color: '1B2A30', isTextBox: true });

s = pres.addSlide({ masterName: 'CONTENT' });                           // 9. cost table
s.addText('What going local costs', { placeholder: 'title' });
table(s, S.cost, ['Model', 'VRAM (MiB)', 'Latency (s)', 'Joules per answer'], 1.2, 9);
s.addNotes('Cells marked pending are filled by the Colab GPU run of notebook 06.');

s = pres.addSlide({ masterName: 'DARK' });                              // 10. limitations
s.addText('Limitations', { placeholder: 'title' });
s.addText('Generated, short meetings · questions written from their source sentences · 84 router training queries · attack prompts from the rule categories · stand-in features until e5 runs',
  { placeholder: 'body' });

pres.writeFile({ fileName: 'report/slides.pptx' }).then(async () => {   // save, then write the theme colours
  try { const { applyTheme } = require(process.env.APPLY_THEME || './tools/apply_theme.js'); await applyTheme('report/slides.pptx', THEME); } catch (e) { }  // optional theme pass
  try { require('child_process').execSync("zip -dq report/slides.pptx '*/'"); } catch (e) { }  // drop folder entries some cloud viewers reject
  console.log('written report/slides.pptx');
});
