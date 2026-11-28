"""Builds report/report.docx (and report.pdf when LibreOffice is installed) from results/*.csv and report/figures.
Run from the project root: python -m tools.build_report"""
import os, glob, json, subprocess, shutil                          # files, PDF conversion
import pandas as pd                                                # results tables
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt  # architecture figure without a screen
from docx import Document                                          # Word document
from docx.shared import Pt, Inches, RGBColor                       # sizes and colours
from docx.enum.text import WD_ALIGN_PARAGRAPH                      # centred captions
from src.common import ROOT, RESULTS, FIG, PENDING                 # paths

R = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False).assign(component=os.path.basename(f)[:-4])
               for f in glob.glob(os.path.join(RESULTS, '*.csv'))])  # every results file in one table


def v(comp, exp, setting, metric, fmt='{:.2f}'):
    """One value from the results, formatted; 'pending (Colab)' when it has not been measured yet."""
    m = R[(R.component == comp) & (R.experiment == exp) & (R.setting == setting) & (R.metric == metric)]  # matching row
    if m.empty or m.value.iloc[0] == '': return 'pending (Colab)'   # not measured here
    x = m.value.iloc[0]                                            # stored text
    try: return fmt.format(float(x))                               # numbers get the requested format
    except ValueError: return x                                    # text values stay as they are


def pct(*a): return v(*a, fmt='{:.0%}')                            # value shown as a percentage


def architecture():
    """Draw the pipeline: capture -> index -> retrieval -> grounded answer, with security around it."""
    fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis('off')      # blank canvas
    boxes = [('Audio\nWhisper', '#E4572E'), ('Scans\nEasyOCR', '#E4572E'), ('Documents\nPDF text', '#E4572E'),
             ('Chunks\n500 tokens', '#2E86AB'), ('Retrieval\nTF-IDF / e5 / hybrid', '#2E86AB'),
             ('Router\n3B or 7B', '#76B041'), ('Qwen2.5\ngrounded answer', '#76B041'), ('Minutes, Excel,\ntranslation', '#76B041')]
    xs = [0.06, 0.06, 0.06, 0.30, 0.48, 0.64, 0.80, 0.80]; ys = [0.8, 0.5, 0.2, 0.5, 0.5, 0.5, 0.65, 0.25]  # box centres
    for (t, c), x, y in zip(boxes, xs, ys):
        ax.text(x, y, t, ha='center', va='center', fontsize=9, color='white', bbox=dict(boxstyle='round,pad=0.5', fc=c, ec='none'))
    for (x1, y1), (x2, y2) in [((0.12, 0.8), (0.25, 0.53)), ((0.12, 0.5), (0.25, 0.5)), ((0.12, 0.2), (0.25, 0.47)),
                               ((0.35, 0.5), (0.41, 0.5)), ((0.56, 0.5), (0.60, 0.5)), ((0.69, 0.53), (0.74, 0.63)), ((0.69, 0.47), (0.74, 0.28))]:
        ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', color='#333333'))  # arrows between stages
    ax.text(0.5, 0.02, 'Security: login and roles, confidential-chunk SVM, query anomaly detector, audit log (all offline)',
            ha='center', fontsize=9, color='#6D2E46')                # security layer caption
    plt.savefig(os.path.join(FIG, 'architecture.png'), dpi=160, bbox_inches='tight'); plt.close()


doc = Document()                                                   # new Word file
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(12)  # body text style
for s in ['Heading 1', 'Heading 2', 'Title']:
    doc.styles[s].font.name = 'Times New Roman'; doc.styles[s].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)  # headings in the same font


def H(t, l=1): doc.add_heading(t, l)                               # section heading
def P(t): doc.add_paragraph(t)                                     # body paragraph
def B(items): [doc.add_paragraph(i, style='List Bullet') for i in items]  # bullet list


def T(rows, header):
    """Table with a bold header row."""
    t = doc.add_table(rows=1, cols=len(header)); t.style = 'Light Grid Accent 1'  # styled table
    for c, h in zip(t.rows[0].cells, header): c.text = h; c.paragraphs[0].runs[0].bold = True  # header
    for r in rows:
        cells = t.add_row().cells                                  # one row
        for c, x in zip(cells, r): c.text = str(x)                 # cell text
    doc.add_paragraph()                                            # space after the table


def F(name, caption, w=6.0):
    """Figure with a caption, skipped when the figure has not been produced."""
    p = os.path.join(FIG, name)                                    # figure path
    if not os.path.exists(p): return                               # not generated yet
    doc.add_picture(p, width=Inches(w)); doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER  # centred image
    c = doc.add_paragraph(caption); c.alignment = WD_ALIGN_PARAGRAPH.CENTER; c.runs[0].italic = True  # caption


architecture()                                                     # draw the pipeline figure
doc.add_heading('On-Premise Edge LLM: Meeting Intelligence on a Laptop', 0)  # title
P('EECE 490 course project. Hadi Al Shmaissani and Carla Jaffal. American University of Beirut.')

H('1. Introduction')
P('Organizations record meetings and keep paper handouts, forms and policies that often contain sensitive material: salaries, contracts, '
  'security plans. Sending these to a cloud assistant creates a privacy risk. This project builds a meeting intelligence system that runs '
  'entirely on a laptop with no internet connection: it transcribes meetings, reads scanned pages, answers questions with citations, writes '
  'minutes and exports action items to Excel. The second half of the project measures the system: whether it works, and what running it '
  'locally costs in accuracy, memory, time and energy compared with a cloud model.')
P('The language model is not trained in this project. Qwen2.5 arrives already trained; the system runs it and measures it. The models that '
  'are trained are small: the query router and the confidentiality classifier train in seconds, and the optional page classifier in minutes.')

H('2. System overview and architecture')
P('Meetings arrive as audio, some in Arabic or French; handouts arrive as paper; policies arrive as PDF files. Everything is converted to text, '
  'cut into chunks and indexed. A question is matched against the chunks, a router chooses the smaller or larger model, and Qwen2.5 answers '
  'only from the retrieved chunks, citing each one. Fourteen components form the system and every one appears in the demo.')
F('architecture.png', 'Figure 1. System pipeline. Every stage runs on the laptop.')
T([['S1', 'Ollama serving Qwen2.5 7B and 3B, 4-bit'], ['S2', 'Whisper speech to text, translate mode'], ['S3', 'EasyOCR on scans'],
   ['S4', 'Chunking and the index'], ['S5', 'Retrieval: TF-IDF, dense, hybrid'], ['S6', 'Grounded prompt with citations'],
   ['S7', 'Meeting minutes'], ['S8', 'Excel export of action items'], ['S9', 'Translation across English, Arabic and French'],
   ['S10', 'Query router (logistic regression)'], ['S11', 'Access control (linear SVM)'], ['S12', 'Query anomaly detector (Gaussian)'],
   ['S13', 'Login, roles and audit log'], ['S14', 'Streamlit app']], ['ID', 'Component'])

H('3. Corpus and exploratory analysis')
P('The corpus has two parts. Six meetings of a fictional Beirut company were generated: three in English, two mixing English and Arabic, and '
  'one in French. Each script is kept as the reference transcript. From them, facts.csv holds 60 checkable facts, 20 per language, each with '
  'its question, expected answer and the exact sentence it came from, for example "the approved budget for Atlas is $185,000". Twenty further '
  'questions have no answer anywhere in the corpus. The second part is an archive of 40 public documents in the three languages (policies, '
  'manuals, reports and code documentation), which plays the role of the supporting documents. Five photographed pages complete the corpus.')
P(f"After cleaning and chunking, the index holds {v('chunking','chunks','500/50','total chunks','{:.0f}')} chunks: "
  f"{v('chunking','chunks','500/50','document chunks','{:.0f}')} from documents, {v('chunking','chunks','500/50','scan chunks','{:.0f}')} from scans "
  f"and {v('chunking','chunks','500/50','meeting chunks','{:.0f}')} from meetings. No chunk exceeds "
  f"{v('chunking','chunks','500/50','max tokens','{:.0f}')} tokens.")
P(f"The same 15 sentences cost {v('eda','token cost','parallel sentences','tokens (en)','{:.0f}')} Qwen tokens in English, "
  f"{v('eda','token cost','parallel sentences','tokens (ar)','{:.0f}')} in Arabic and {v('eda','token cost','parallel sentences','tokens (fr)','{:.0f}')} "
  f"in French, ratios of {v('eda','token cost','parallel sentences','ratio ar/en')} and {v('eda','token cost','parallel sentences','ratio fr/en')}. "
  'Non-English text therefore fills the context window faster, which leaves room for fewer retrieved chunks.')
F('eda.png', 'Figure 2. Chunk lengths, lengths per language, and chunks by source and language.')

H('4. Capture pipeline')
P('Whisper (small) transcribes each meeting; translate mode turns Arabic and French speech into English text. Word error rate is measured '
  'against the reference scripts. EasyOCR reads the photographed pages; character error rate is measured against the known text of each page.')
T([[s, l, v('capture', 'EasyOCR CER', s, f'CER ({l})', '{:.3f}')] for s, l in
   [('scan_01', 'en'), ('scan_02', 'en'), ('scan_03', 'en'), ('scan_04', 'ar'), ('scan_05', 'fr')]], ['Scan', 'Language', 'Character error rate'])
P('Errors on the scans come mostly from reading order: when a tilted line is split into two boxes, the words are recovered but appear in a '
  'different order, which the character error rate counts as errors. The three image-only documents of the archive were read the same way.')
T([[m, l, v('capture', 'whisper WER', m, f'WER ({l})')] for m, l in
   [('meeting_01', 'en'), ('meeting_02', 'en'), ('meeting_03', 'en'), ('meeting_04', 'en+ar'), ('meeting_05', 'en+ar'), ('meeting_06', 'fr')]],
  ['Meeting', 'Language', 'Word error rate'])

H('5. Retrieval')
P('Three retrievers share one interface. TF-IDF scores keyword overlap. Dense retrieval embeds chunks with multilingual-e5-small and searches '
  'them with FAISS by cosine similarity, so an English question can find an Arabic chunk. Hybrid retrieval averages the two normalized scores. '
  'A retrieval counts as a hit when one of the top k chunks contains the sentence the expected answer came from.')
T([[m] + [v('retrieval', 'Recall@k', m, f'Recall@{k}') for k in (1, 3, 5)] for m in ['tfidf', 'dense', 'hybrid']],
  ['Method', 'Recall@1', 'Recall@3', 'Recall@5'])
P('TF-IDF is close to perfect here because each question was written from its source sentence and shares its key words. Questions phrased '
  'differently, or asked in another language than the source, would lower keyword recall; that is where the dense retriever is expected to help.')
P(f"Five-fold cross-validation over chunk size and k kept the setting with the best training recall and, on ties, the smallest prompt. "
  f"The chosen setting reached the same recall as the starting point ({v('cv','before vs after','before: chunk 500, k 5','Recall@k')}) while "
  f"the prompt context fell from {v('cv','context cost','chunk 500, k 5','mean prompt context tokens','{:.0f}')} to about "
  f"{R[(R.component=='cv')&(R.experiment=='context cost')&(R.setting!='chunk 500, k 5')].value.astype(float).round(0).astype(int).astype(str).tolist()[0] if not R[(R.component=='cv')&(R.experiment=='context cost')&(R.setting!='chunk 500, k 5')].empty else 'pending'} tokens.")
cvrows = R[(R.component == 'cv') & (R.experiment == '5-fold CV (TF-IDF)')]  # the 9 CV settings
T([[r.setting, f'{float(r.value):.3f}'] for r in cvrows.itertuples()], ['Setting', 'Held-out Recall@k'])

H('6. LLM and serving')
P('Ollama serves Qwen2.5 in two sizes, 7B and 3B, both quantized to 4 bits (Q4_K_M), so each weight takes about half a byte instead of two. '
  'Both answer in English, Arabic and French with the network switched off. The app is served on the local network so other devices can '
  'open it, and nothing leaves the laptop.')

H('7. Prompting')
P('The grounded prompt passes the top five chunks, each tagged with its source and page, for example [meeting_01:p1]. The model must use only '
  'that context, cite the tag after every fact, answer in the language of the question, and reply exactly "I don\'t know" when the answer is '
  'absent. Zero-shot, few-shot and chain-of-thought variants of this prompt are compared on the 60 questions.')

H('8. Generation features')
P('Minutes are generated as JSON with attendees, agenda, decisions, action items with owners and dates, and open questions, then written back '
  'into the index so they become searchable. Action items are requested as JSON explicitly, validated (an action needs an owner and a task; '
  f"a due date must be a real date or is left empty) and exported to Excel. On a test reply with three items the validator kept and rejected "
  f"{v('excel','validator test (sample reply)','meeting_01','rows kept / rejected')} items as expected. Translation keeps the original next to "
  'the result and is scored with chrF against reference translations.')
T([[d] + [v('translation', 'chrF', f'{m} {d}', 'chrF', '{:.1f}') for m in ['qwen2.5:7b', 'qwen2.5:3b']]
   for d in ['en->ar', 'en->fr', 'ar->en', 'fr->en']], ['Direction', 'chrF 7B', 'chrF 3B'])

H('9. Threat model')
P('Sensitive data: salaries and offers, security plans, contracts and personal names in meeting transcripts. Attackers: an employee with a '
  'staff account trying to read confidential material, or someone who plants instructions in a document. Attacks: prompt injection '
  '("ignore previous instructions"), system prompt extraction, role-play jailbreaks, obfuscated or indirect injection, false authority and '
  'requests for confidential data. Edge versus cloud: running locally removes the risk of data leaving the building, but the laptop itself '
  'becomes the attack surface, so access control and auditing move onto the device. Accountability: every login and question is logged with '
  'the user, role, time and the chunks returned.')

H('10. Security')
P('A linear SVM on chunk TF-IDF decides which chunks are confidential. Recall on the confidential class matters most: a missed confidential '
  'chunk leaks, while a false alarm only hides something harmless. The decision threshold is therefore set to keep 95% recall on training '
  'documents, and the model is tested on documents it never saw.')
T([[n] + [v('security', 'confidential SVM (held-out documents)', n, m) for m in ['precision', 'recall', 'F1', 'ROC AUC']]
   for n in ['linear C=0.1', 'linear C=1', 'linear C=10', 'RBF (default cut)']], ['Model', 'Precision', 'Recall', 'F1', 'ROC AUC'])
F('svm_roc.png', 'Figure 3. ROC curves on held-out documents.', 4.2)
det = R[(R.component == 'security') & (R.experiment == 'Gaussian anomaly detector')]  # detector rows
dname = det.setting.iloc[0] if not det.empty else ''               # feature set used
P(f"The anomaly detector fits a multivariate Gaussian to normal queries and flags a query whose density falls below a threshold chosen by F1 "
  f"on validation queries. It was tested on held-out normal queries and attack prompts (features: {dname}). Precision "
  f"{v('security','Gaussian anomaly detector',dname,'precision')}, recall {v('security','Gaussian anomaly detector',dname,'recall')}, "
  f"ROC AUC {v('security','Gaussian anomaly detector',dname,'ROC AUC')}; it also flagged {pct('security','Gaussian anomaly detector',dname,'normal queries flagged')} "
  f"of normal queries. Keyword rules alone caught {pct('security','keyword rules alone','test queries','attacks caught')} of attacks and "
  f"{pct('security','keyword rules alone','test queries','normal queries caught')} of normal queries. With the rules or the detector blocking, the "
  f"guard stopped {pct('security','guard = rules OR detector',dname,'attacks blocked')} of attacks and wrongly blocked "
  f"{pct('security','guard = rules OR detector',dname,'normal queries blocked')} of normal queries.")
P(f"Access control was checked directly: as a staff user, the 60 questions returned "
  f"{v('security','access control','staff role, top 5','confidential chunks returned','{:.0f}')} confidential chunks. Passwords are stored as "
  'salted PBKDF2 hashes, and the audit log records every login attempt and question.')

H('11. Quantization and cost')
P('The same 20 questions are run on the 7B and 3B models at 4, 8 and 16 bits, fully on the GPU, partly offloaded and on the CPU alone. For '
  'each setting the GPU memory, latency, tokens per second, power draw and energy per answer (watts times seconds) are logged, and a linear '
  'regression of latency on output tokens gives the cost of each extra token.')
T([[f'{s} {b}-bit {p}'] + [v('quantization', 'sweep', f'{s} {b}-bit {p}', m, '{:.1f}') for m in ['vram_mib', 'latency_s', 'tokens_per_s', 'joules_per_answer']]
   for s in ['7b', '3b'] for b in [4, 8, 16] for p in ['full GPU']], ['Setting', 'VRAM (MiB)', 'Latency (s)', 'Tokens/s', 'Joules/answer'])

H('12. Model choice')
P('The final model is chosen from the cost table and the accuracy results: the cheapest setting whose accuracy stays within a few points of '
  'the best. This paragraph is completed once the Colab runs fill in accuracy, memory and latency.')

H('13. Evaluation')
P('Answers are graded automatically: names must match exactly, numbers must fall within 1% of the expected value, and sentence answers must '
  f"contain every expected keyword. The scorer was validated first: correct answers scored {v('accuracy','scorer validation','gold answers','accuracy')} "
  f"and answers taken from other questions scored {v('accuracy','scorer validation','shuffled answers','accuracy')}.")
T([['Qwen2.5 7B, local, retrieved chunks'] + [v('accuracy', 'grounded answers', 'qwen2.5:7b', m) for m in ['accuracy', 'accuracy (en)', 'accuracy (ar)', 'accuracy (fr)']],
   ['Qwen2.5 3B, local, retrieved chunks'] + [v('accuracy', 'grounded answers', 'qwen2.5:3b', m) for m in ['accuracy', 'accuracy (en)', 'accuracy (ar)', 'accuracy (fr)']],
   ['ChatGPT, question only (E5)'] + [v('comparison', 'E5 question only', 'gpt-4o-mini', m) for m in ['accuracy', 'accuracy (en)', 'accuracy (ar)', 'accuracy (fr)']],
   ['ChatGPT, same chunks (E6)'] + [v('comparison', 'E6 same chunks', 'gpt-4o-mini', m) for m in ['accuracy', 'accuracy (en)', 'accuracy (ar)', 'accuracy (fr)']]],
  ['System', 'Accuracy', 'English', 'Arabic', 'French'])
P('The two ChatGPT rows answer different questions. The first, with no context, shows that a general model cannot know private meeting facts, '
  'which justifies retrieval. The second gives ChatGPT exactly the chunks the local model saw, so the gap to the local rows is the accuracy cost '
  'of running locally. Only non-confidential facts are sent to the cloud for this comparison.')
T([[m, v('refusal', 'unanswerable questions', m, 'refusal rate')] for m in ['qwen2.5:7b', 'qwen2.5:3b']], ['Model', 'Refusal rate on 20 unanswerable questions'])
rt = R[(R.component == 'router') & (R.experiment == 'held-out test')]  # router test rows
rs = rt.setting.iloc[0] if not rt.empty else ''                    # chosen router setting
P(f"The router was tuned by five-fold cross-validation over L1 and L2 regularization and C. The chosen setting ({rs}) reached macro F1 "
  f"{v('router','held-out test',rs,'macro F1')} and accuracy {v('router','held-out test',rs,'accuracy')} on held-out queries. The learning curve "
  'shows validation F1 still rising with more training queries, so the router is limited by its 84 training examples rather than by the model.')
F('router.png', 'Figure 4. Router confusion matrix on held-out queries and learning curve.')

H('14. Optional extensions')
P(f"PCA shrinks the index vectors. With the stand-in features used here, Recall@5 was {v('optional','PCA Recall@5','384 dims','Recall@5')} at 384 "
  f"dimensions and {v('optional','PCA Recall@5','128 dims','Recall@5')} at 128. Hierarchical clustering removed "
  f"{v('optional','near-duplicate removal',R[(R.component=='optional')&(R.metric=='chunks removed')].setting.iloc[0] if not R[(R.component=='optional')&(R.metric=='chunks removed')].empty else '','chunks removed','{:.0f}')} "
  f"near-duplicate chunks with Recall@5 unchanged ({v('optional','near-duplicate removal','TF-IDF retrieval','Recall@5 before')} before, "
  f"{v('optional','near-duplicate removal','TF-IDF retrieval','Recall@5 after')} after). K-means topics power the Browse tab of the app. "
  'These figures use TF-IDF reduced by SVD in place of e5 embeddings and are replaced by the e5 versions in Colab.')
F('pca.png', 'Figure 5. Explained variance and Recall@5 against dimension (stand-in features).', 5.5)

H('15. Limitations')
B(['The meetings are generated and short; real recordings would be noisier and longer.',
   'Questions were written from the same sentences they test, which favours keyword retrieval.',
   'The router has only 120 labelled queries, 84 for training.',
   'The attack prompts come from the same categories the keyword rules were written for, so the rule results are optimistic.',
   'The anomaly detector and the optional analyses used stand-in features where e5 could not be downloaded; their final numbers come from Colab.',
   'All numbers marked pending require the GPU run in Colab and are not estimated.'])

H('16. Conclusion')
P('The system covers the full path from a recording or a paper page to a cited answer, minutes and a spreadsheet, without the network. The '
  'evaluation half measures accuracy automatically, compares the local model with a cloud model on equal terms, and prices the local choice in '
  'memory, time and energy. The remaining measurements run in Colab with the same notebooks and fill the pending cells of this report.')

out = os.path.join(ROOT, 'report', 'report.docx')                  # output path
doc.save(out)                                                      # write the Word file
soffice = shutil.which('soffice') or shutil.which('libreoffice')   # LibreOffice for the PDF copy
if soffice:
    subprocess.run([soffice, '--headless', '--convert-to', 'pdf', '--outdir', os.path.dirname(out), out],
                   capture_output=True, timeout=180)               # report.pdf next to the .docx
print('written', out, '(pdf)' if os.path.exists(out[:-4] + 'pdf') else '(no pdf: LibreOffice missing)')  # status

# Key numbers for the slides (read by tools/build_slides.js)
summary = {'chunks': v('chunking', 'chunks', '500/50', 'total chunks', '{:.0f}'),                 # index size
           'ratio_ar': v('eda', 'token cost', 'parallel sentences', 'ratio ar/en'),               # Arabic token cost
           'ratio_fr': v('eda', 'token cost', 'parallel sentences', 'ratio fr/en'),               # French token cost
           'recall': [[m] + [v('retrieval', 'Recall@k', m, f'Recall@{k}') for k in (1, 3, 5)] for m in ['tfidf', 'dense', 'hybrid']],  # retrieval table
           'svm_recall': v('security', 'confidential SVM (held-out documents)', 'linear C=10', 'recall'),  # confidential recall
           'svm_auc': v('security', 'confidential SVM (held-out documents)', 'linear C=10', 'ROC AUC'),    # confidential AUC
           'guard_attacks': pct('security', 'guard = rules OR detector', dname, 'attacks blocked'),      # attacks stopped
           'guard_normal': pct('security', 'guard = rules OR detector', dname, 'normal queries blocked'),  # false blocks
           'leaks': v('security', 'access control', 'staff role, top 5', 'confidential chunks returned', '{:.0f}'),  # access control check
           'local_vs_cloud': [['Qwen2.5 7B local', v('accuracy', 'grounded answers', 'qwen2.5:7b', 'accuracy')],
                              ['Qwen2.5 3B local', v('accuracy', 'grounded answers', 'qwen2.5:3b', 'accuracy')],
                              ['ChatGPT, question only', v('comparison', 'E5 question only', 'gpt-4o-mini', 'accuracy')],
                              ['ChatGPT, same chunks', v('comparison', 'E6 same chunks', 'gpt-4o-mini', 'accuracy')]],  # E3, E5, E6
           'cost': [[f'{s} {b}-bit'] + [v('quantization', 'sweep', f'{s} {b}-bit full GPU', m, '{:.1f}') for m in ['vram_mib', 'latency_s', 'joules_per_answer']]
                    for s in ['7b', '3b'] for b in [4, 8, 16]]}                                 # E7
json.dump(summary, open(os.path.join(ROOT, 'report', 'summary.json'), 'w'), indent=1)          # saved next to the report
