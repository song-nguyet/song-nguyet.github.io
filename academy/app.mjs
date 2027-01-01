import { LESSON_MANIFEST } from './content.mjs';
import { runExperiment } from './experiments.mjs';
import {
  ACADEMY_PROGRESS_KEY,
  createPlatformAdapter,
  createProgressStore,
} from './runtime.mjs';

const copy = {
  vi: {
    htmlLang: 'vi',
    skip: 'Chuyển tới nội dung bài học',
    title: 'Học tín hiệu phía sau con số',
    lede: 'Bảy bài ngắn. Thí nghiệm mẫu có thể lặp lại, nhãn bằng chứng trung thực và tiến độ chỉ lưu trên máy này.',
    start: 'Bắt đầu lộ trình',
    startResume: 'Tiếp tục lộ trình',
    lab: 'Khám phá phòng thí nghiệm',
    appendix: 'Phụ lục nâng cao',
    reference: 'Thuật ngữ & Bằng chứng',
    hub: 'Về trang chính',
    language: 'Ngôn ngữ',
    progress: 'Tiến độ',
    progressValue: (done, total) => `${done} / ${total} bài học`,
    reset: 'Đặt lại tiến độ',
    resetDone: 'Đã xóa tiến độ trên máy này.',
    resetFailed: 'Không thể xóa toàn bộ tiến độ lưu trên trình duyệt. Đã đặt lại phiên hiện tại; hãy thử lại.',
    exportProgress: 'Xuất tiến độ',
    importProgress: 'Nhập tiến độ',
    transferTitleExport: 'Xuất tiến độ dạng JSON',
    transferTitleImport: 'Nhập tiến độ từ JSON',
    transferHelpExport: 'Sao chép JSON bên dưới hoặc tải tệp để chuyển sang máy khác. Tệp chỉ chứa tiến độ học cục bộ.',
    transferHelpImport: 'Dán JSON đã xuất hoặc chọn tệp .json. Nhập sẽ thay thế tiến độ hiện tại trên máy này.',
    transferJsonLabel: 'JSON tiến độ',
    chooseJsonFile: 'Chọn tệp JSON',
    downloadJson: 'Tải tệp JSON',
    applyImport: 'Áp dụng nhập',
    closeTransfer: 'Đóng',
    exportReady: 'Đã tạo JSON tiến độ. Sao chép nội dung hoặc tải tệp.',
    exportSavedAndroid: (location) => `Đã lưu tệp JSON vào ${location}.`,
    importDone: 'Đã nhập tiến độ từ JSON.',
    importEmpty: 'Hãy dán JSON hoặc chọn tệp trước.',
    importInvalidJson: 'Không đọc được JSON.',
    importUnsupportedFormat: 'Tệp này không phải tiến độ Neuralese Academy.',
    importUnsupportedVersion: 'Phiên bản tiến độ không được hỗ trợ.',
    importInvalidShape: 'Cấu trúc tiến độ không hợp lệ.',
    importFileError: 'Không thể đọc tệp đã chọn.',
    importFileLoaded: 'Đã nạp tệp JSON. Chọn “Áp dụng nhập” để thay thế tiến độ.',
    nav: 'Các bài học Academy',
    lessonMeta: (index, total) => `Bài ${index} / ${total}`,
    concept: 'Khái niệm',
    experiment: 'Thí nghiệm',
    evidence: 'Bằng chứng',
    continue: 'Tiếp tục',
    check: 'Kiểm tra',
    next: 'Bài tiếp theo',
    finish: 'Xem tổng kết',
    previous: 'Bài trước',
    checkPassed: '✓ Đã đạt kiểm tra của bài này.',
    checkPending: 'Chưa đạt. Hoàn thành thí nghiệm và kiểm tra để mở khóa bài tiếp theo.',
    checkComplete: 'Bài này đã hoàn thành.',
    lessonLocked: 'Bài này đã khóa. Hoàn thành bài trước để mở khóa.',
    fallback: 'Một số khả năng của trình duyệt không khả dụng. Bài học vẫn đọc và làm được bằng chữ cùng các điều khiển thông thường.',
    source: 'Nguồn',
    limitation: 'Giới hạn',
    openSource: 'Mở nguồn gốc',
    checkpoint: 'Điểm dừng cuối',
    summaryTitle: 'Tổng kết hoàn thành',
    summaryIntro: 'Đây là sổ theo dõi cục bộ, không phải bài thi. Bảy bài chỉ hoàn thành khi mỗi kiểm tra đạt.',
    summaryDone: 'Đã hoàn thành cả bảy bài và bảy kiểm tra.',
    summaryPending: 'Còn kiểm tra chưa đạt. Quay lại bài còn thiếu để hoàn thành.',
    summaryList: 'Trạng thái các bài học',
    passed: 'Đã đạt',
    pending: 'Chưa đạt',
    footer: 'Tiến độ được lưu cục bộ trong trình duyệt này theo khóa',
    vectorX: 'Tọa độ x',
    vectorY: 'Tọa độ y',
    vectorReset: 'Về vectơ ban đầu',
    vectorDistance: 'Khoảng cách',
    vectorDirection: 'Hướng (độ)',
    vectorProjection: 'Chiếu lên trục đầu',
    vectorLost: 'Khi chỉ giữ một chiều, thông tin theo chiều còn lại không còn nhìn thấy.',
    relayLinear: 'Đường biến đổi tuyến tính',
    relayLearned: 'Đường cầu nối đã học',
    relayRaw: 'Đường truyền thẳng',
    relaySender: 'Trạng thái gửi cố định',
    relayPaths: 'Các đường đã chọn',
    relayChoose: 'Chọn ít nhất đường truyền thẳng và đường cầu nối đã học để so sánh.',
    wireSize: 'Kích thước khung mẫu',
    wireTamper: 'Thay đổi một byte',
    wireBefore: 'Khung mẫu trước khi thay đổi',
    wireAfter: 'Khung mẫu sau khi thay đổi',
    wireAccepted: 'Được chấp nhận',
    wireRejected: 'Bị từ chối',
    wireAnswer: 'Xác định trạng thái kiểm tra trước và sau khi thay đổi:',
    wireSections: 'Bố cục',
    wireChangedIndex: 'Vị trí byte đã đổi',
    wireBytes: 'Các byte mẫu',
    wireNoTamper: 'Chưa thay đổi byte nào.',
    firewallConclusion: 'Kết luận được phép',
    firewallScoped: 'Chỉ trong phép thử này',
    firewallGeneral: 'Quyền riêng tư chung',
    firewallScope: 'Minh họa 8-bit đơn giản hóa, không phải phép thử C02 16-bit.',
    firewallBefore: 'Trước khi lọc',
    firewallAfter: 'Sau khi lọc',
    firewallRecovered: 'bit đọc được',
    evidenceCard: (index) => `Thẻ ${index + 1}`,
    evidenceStatus: 'Trạng thái',
    evidenceSourceRef: 'Nguồn và phiên bản',
    evidenceChoose: 'Chọn thẻ phù hợp với cả trạng thái, nguồn và giới hạn:',
    evidenceMatch: 'Khớp',
    evidenceNoMatch: 'Chưa khớp',
    demoResult: 'Kết quả mẫu',
    depthTarget: 'Tầng nhận trong mô hình mẫu 30 tầng',
    depthRemaining: 'Số tầng còn lại sau tầng nhận',
    depthWindow: 'Cửa sổ tín hiệu mẫu',
    depthDistance: 'Khoảng cách tầng gửi–nhận',
    depthTested: 'Các tầng đã thử',
    depthHint: 'Thử ít nhất một tầng sớm (≤ 10) và một tầng muộn (≥ 22).',
    depthScope: 'Mô hình 30 tầng chỉ là đồ họa; cửa sổ tín hiệu là công thức mẫu, không phải phép đo mô hình thật.',
    multislotMode: 'Chế độ ngân sách khớp',
    multislotK4: 'Bốn khe khác nhau (K=4)',
    multislotRepeat: 'Bốn bản sao của một khe (K=1 × 4)',
    multislotSlots: 'Các khe mẫu',
    multislotDistinct: 'Số giá trị khác nhau',
    multislotBytes: 'Tổng byte khớp',
    multislotToy: 'Kết quả mẫu',
    multislotHint: 'Xem cả hai chế độ để so sánh cùng ngân sách.',
    multislotScope: 'Minh họa không dùng trọng số mô hình và không kết luận phương án nào luôn tốt hơn; xem thẻ bằng chứng C48/C53/C54.',
  },
  en: {
    htmlLang: 'en',
    skip: 'Skip to lesson content',
    title: 'Learn the signal behind the number',
    lede: 'Seven short lessons. Deterministic toy experiments, honest evidence labels, and progress stored only on this device.',
    start: 'Start the path',
    startResume: 'Continue the path',
    lab: 'Explore the lab',
    appendix: 'Advanced appendix',
    reference: 'Glossary & claims',
    hub: 'Back to hub',
    language: 'Language',
    progress: 'Progress',
    progressValue: (done, total) => `${done} / ${total} lessons`,
    reset: 'Reset progress',
    resetDone: 'Progress has been cleared on this device.',
    resetFailed: 'Saved browser progress could not be fully removed. The current session was reset; try again.',
    exportProgress: 'Export progress',
    importProgress: 'Import progress',
    transferTitleExport: 'Export progress as JSON',
    transferTitleImport: 'Import progress from JSON',
    transferHelpExport: 'Copy the JSON below or download the file to move it to another device. It contains local learning progress only.',
    transferHelpImport: 'Paste exported JSON or choose a .json file. Importing replaces the progress currently on this device.',
    transferJsonLabel: 'Progress JSON',
    chooseJsonFile: 'Choose JSON file',
    downloadJson: 'Download JSON file',
    applyImport: 'Apply import',
    closeTransfer: 'Close',
    exportReady: 'Progress JSON generated. Copy the text or download the file.',
    exportSavedAndroid: (location) => `Saved the JSON file to ${location}.`,
    importDone: 'Progress imported from JSON.',
    importEmpty: 'Paste JSON or choose a file first.',
    importInvalidJson: 'Could not read that JSON.',
    importUnsupportedFormat: 'This is not a Neuralese Academy progress file.',
    importUnsupportedVersion: 'That progress version is not supported.',
    importInvalidShape: 'The progress structure is invalid.',
    importFileError: 'Could not read the selected file.',
    importFileLoaded: 'JSON file loaded. Choose “Apply import” to replace progress.',
    nav: 'Academy lessons',
    lessonMeta: (index, total) => `Lesson ${index} / ${total}`,
    concept: 'Concept',
    experiment: 'Experiment',
    evidence: 'Evidence',
    continue: 'Continue',
    check: 'Check',
    next: 'Next lesson',
    finish: 'View summary',
    previous: 'Previous lesson',
    checkPassed: '✓ This lesson’s check is complete.',
    checkPending: 'Not yet. Finish the experiment and check to unlock the next lesson.',
    checkComplete: 'This lesson is complete.',
    lessonLocked: 'This lesson is locked. Complete earlier lessons to unlock.',
    fallback: 'Some browser capabilities are unavailable. Lessons remain usable as text with ordinary controls.',
    source: 'Source',
    limitation: 'Limitation',
    openSource: 'Open source',
    checkpoint: 'Final checkpoint',
    summaryTitle: 'Completion summary',
    summaryIntro: 'This is local bookkeeping, not another exam. The seven lessons count only when each check passes.',
    summaryDone: 'All seven lessons and seven checks are complete.',
    summaryPending: 'Some checks are still open. Return to the remaining lessons to finish.',
    summaryList: 'Lesson status',
    passed: 'Passed',
    pending: 'Not yet',
    footer: 'Progress is stored locally in this browser under the key',
    vectorX: 'x coordinate',
    vectorY: 'y coordinate',
    vectorReset: 'Reset to starting vector',
    vectorDistance: 'Distance',
    vectorDirection: 'Direction (degrees)',
    vectorProjection: 'First-axis projection',
    vectorLost: 'Keeping only one dimension hides the information along the other.',
    relayLinear: 'Linear transform path',
    relayLearned: 'Simulated learned bridge',
    relayRaw: 'Raw path',
    relaySender: 'Fixed sender state',
    relayPaths: 'Selected paths',
    relayChoose: 'Select at least the raw path and the simulated learned bridge to compare.',
    wireSize: 'Example frame size',
    wireTamper: 'Change one byte',
    wireBefore: 'Example frame before the change',
    wireAfter: 'Example frame after the change',
    wireAccepted: 'Accepted',
    wireRejected: 'Rejected',
    wireAnswer: 'Identify the verification state before and after the change:',
    wireSections: 'Layout',
    wireChangedIndex: 'Changed byte index',
    wireBytes: 'Example bytes',
    wireNoTamper: 'No byte has been changed.',
    firewallConclusion: 'Allowed conclusion',
    firewallScoped: 'Only within this probe',
    firewallGeneral: 'General privacy',
    firewallScope: 'Simplified 8-bit illustration, not the measured 16-bit C02 probe.',
    firewallBefore: 'Before filtering',
    firewallAfter: 'After filtering',
    firewallRecovered: 'bits recovered',
    evidenceCard: (index) => `Card ${index + 1}`,
    evidenceStatus: 'Status',
    evidenceSourceRef: 'Source and version',
    evidenceChoose: 'Choose the card matching status, source, and limitation together:',
    evidenceMatch: 'Match',
    evidenceNoMatch: 'No match',
    demoResult: 'Toy result',
    depthTarget: 'Receiver layer in the toy 30-layer model',
    depthRemaining: 'Layers remaining after receiver layer',
    depthWindow: 'Toy signal window',
    depthDistance: 'Sender–receiver layer distance',
    depthTested: 'Tested layers',
    depthHint: 'Try at least one early layer (≤ 10) and one late layer (≥ 22).',
    depthScope: 'The 30-layer model is a diagram; the signal window is a toy formula, not a real model measurement.',
    multislotMode: 'Matched-budget mode',
    multislotK4: 'Four distinct slots (K=4)',
    multislotRepeat: 'Four copies of one slot (K=1 × 4)',
    multislotSlots: 'Toy slots',
    multislotDistinct: 'Distinct values',
    multislotBytes: 'Matched total bytes',
    multislotToy: 'Toy result',
    multislotHint: 'View both modes to compare equal budgets.',
    multislotScope: 'The illustration uses no model weights and does not claim either option always wins; read the C48/C53/C54 evidence cards.',
  },
};

const statusIcons = {
  'measured (internal)': '▣',
  demo: '◇',
  'formal model': '∑',
  'open question': '?',
};

function slug(value) {
  return value.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '');
}

let hDocument = globalThis.document;
function h(tag, attributes = {}, ...children) {
  const node = hDocument.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (value === false || value === null || value === undefined) continue;
    if (name === 'className') node.className = value;
    else if (name === 'text') node.textContent = value;
    else if (name.startsWith('on') && typeof value === 'function') node.addEventListener(name.slice(2).toLowerCase(), value);
    else if (name === 'checked' || name === 'disabled' || name === 'hidden') node[name] = Boolean(value);
    else node.setAttribute(name, value === true ? '' : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(typeof child === 'string' || typeof child === 'number' ? hDocument.createTextNode(String(child)) : child);
  }
  return node;
}

export function lessonFromHash(hash, lessons = LESSON_MANIFEST) {
  const match = /^#lesson\/([^/?#]+)$/.exec(hash ?? '');
  const id = match ? decodeURIComponent(match[1]) : null;
  return lessons.find(lesson => lesson.id === id) ?? null;
}

function isLessonComplete(progressStore, lesson) {
  return lesson.completion.stepIds.every(stepId => progressStore.load().completedSteps[lesson.id]?.includes(stepId));
}

function isLessonLocked(progressStore, lesson, lessons = LESSON_MANIFEST) {
  const index = lessons.findIndex(item => item.id === lesson.id);
  if (index <= 0) return false;
  return lessons.slice(0, index).some(previous => !isLessonComplete(progressStore, previous));
}

function firstIncompleteLesson(progressStore, lessons = LESSON_MANIFEST) {
  const progress = progressStore.load();
  const lesson = lessons.find(item => (
    item.completion.stepIds.some(stepId => !progress.completedSteps[item.id]?.includes(stepId))
  )) ?? lessons[lessons.length - 1];
  // If stored progress has gaps, never select a lesson whose prerequisite is incomplete.
  return lessons.find(item => !isLessonLocked(progressStore, item, lessons) &&
    item.completion.stepIds.some(stepId => !progress.completedSteps[item.id]?.includes(stepId))) ?? lesson;
}

function resolveLesson(hash, progressStore, lessons = LESSON_MANIFEST) {
  const requested = lessonFromHash(hash, lessons);
  if (requested && !isLessonLocked(progressStore, requested, lessons)) return requested;
  return firstIncompleteLesson(progressStore, lessons);
}

function statusBadge(status) {
  const key = slug(status);
  return h('span', { className: `academy-status academy-status--${key}` },
    h('span', { 'aria-hidden': 'true', text: statusIcons[status] ?? '•' }),
    status,
  );
}

function resultList(entries) {
  return h('dl', {}, entries.flatMap(([term, value]) => [
    h('dt', { text: term }),
    h('dd', {}, value),
  ]));
}

function resetButton(label, onReset) {
  return h('button', {
    type: 'button',
    className: 'academy-button academy-button--quiet',
    onClick: onReset,
    text: label,
  });
}

function renderVector(body, lesson, language, input, onChange) {
  const text = copy[language];
  const result = runExperiment('vector', input);
  body.replaceChildren(
    h('div', { className: 'academy-field' },
      h('label', { for: 'vector-x', text: text.vectorX }),
      h('input', {
        id: 'vector-x', className: 'academy-input', type: 'number', step: '0.5', value: input.x ?? 1,
        onInput: event => onChange({ ...input, x: Number(event.target.value), reset: false }),
      }),
    ),
    h('div', { className: 'academy-field' },
      h('label', { for: 'vector-y', text: text.vectorY }),
      h('input', {
        id: 'vector-y', className: 'academy-input', type: 'number', step: '0.5', value: input.y ?? 0,
        onInput: event => onChange({ ...input, y: Number(event.target.value), reset: false }),
      }),
    ),
    h('div', { className: 'academy-actions' },
      resetButton(text.vectorReset, () => onChange({ x: 1, y: 0, reset: true })),
    ),
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      resultList([
        ['vector', `[${result.vector.join(', ')}]`],
        [text.vectorDistance, result.distance.toFixed(3)],
        [text.vectorDirection, result.directionDegrees === null ? '—' : result.directionDegrees.toFixed(1)],
        [text.vectorProjection, `[${result.projection.join(', ')}]`],
        [text.demoResult, result.complete ? text.passed : text.pending],
      ]),
      h('p', { text: text.vectorLost }),
    ),
  );
}

function renderRelay(body, lesson, language, input, onChange) {
  const text = copy[language];
  const comparedPaths = Array.isArray(input.comparedPaths) ? input.comparedPaths : [];
  const result = runExperiment('relay', { comparedPaths });
  const toggle = path => {
    const next = comparedPaths.includes(path)
      ? comparedPaths.filter(item => item !== path)
      : [...comparedPaths, path];
    onChange({ comparedPaths: next });
  };
  const labels = {
    raw: text.relayRaw,
    linear: text.relayLinear,
    learned: text.relayLearned,
  };
  body.replaceChildren(
    h('p', { text: `${text.relaySender}: [${result.sender.join(', ')}]` }),
    h('fieldset', { className: 'academy-fieldset' },
      h('legend', { text: text.relayPaths }),
      Object.entries(labels).map(([path, label]) => h('label', { className: 'academy-choice' },
        h('input', { type: 'checkbox', checked: comparedPaths.includes(path), onChange: () => toggle(path) }),
        h('span', { text: `${label}: [${result.paths[path].join(', ')}]` }),
      )),
    ),
    h('p', { text: text.relayChoose }),
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      resultList(Object.entries(labels).map(([path, label]) => [label, `[${result.paths[path].join(', ')}]`])),
    ),
  );
}

function renderWire(body, lesson, language, input, onChange) {
  const text = copy[language];
  const frameSize = input.frameSize === 76 ? 76 : 52;
  const result = runExperiment('wire', { ...input, frameSize });
  const answer = input.answer ?? {};
  const stateLabel = value => value === 'accepted' ? text.wireAccepted : value === 'rejected' ? text.wireRejected : '—';
  const stateOf = result.verification;
  body.replaceChildren(
    h('div', { className: 'academy-field' },
      h('label', { for: 'wire-size', text: text.wireSize }),
      h('select', {
        id: 'wire-size', className: 'academy-select', value: String(frameSize),
        onChange: event => onChange({ ...input, frameSize: Number(event.target.value) }),
      }, h('option', { value: '52', text: '52 bytes' }), h('option', { value: '76', text: '76 bytes' })),
    ),
    h('label', { className: 'academy-choice' },
      h('input', {
        type: 'checkbox', checked: input.tamper === true,
        onChange: event => onChange({ ...input, tamper: event.target.checked }),
      }),
      h('span', { text: text.wireTamper }),
    ),
    h('fieldset', { className: 'academy-fieldset' },
      h('legend', { text: text.wireAnswer }),
      h('div', { className: 'academy-field' },
        h('label', { for: 'wire-before', text: text.wireBefore }),
        h('select', {
          id: 'wire-before', className: 'academy-select', value: answer.before ?? '',
          onChange: event => onChange({ ...input, answer: { ...answer, before: event.target.value } }),
        }, h('option', { value: '', text: '—' }), h('option', { value: 'accepted', text: text.wireAccepted }), h('option', { value: 'rejected', text: text.wireRejected })),
      ),
      h('div', { className: 'academy-field' },
        h('label', { for: 'wire-after', text: text.wireAfter }),
        h('select', {
          id: 'wire-after', className: 'academy-select', value: answer.after ?? '',
          onChange: event => onChange({ ...input, answer: { ...answer, after: event.target.value } }),
        }, h('option', { value: '', text: '—' }), h('option', { value: 'accepted', text: text.wireAccepted }), h('option', { value: 'rejected', text: text.wireRejected })),
      ),
    ),
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      resultList([
        [text.wireSections, result.sections.map(section => `${section.id}: +${section.offset} × ${section.length}`).join(' · ')],
        [text.wireChangedIndex, result.tamperedIndex === null ? text.wireNoTamper : String(result.tamperedIndex)],
        [text.wireAfter, stateLabel(stateOf)],
      ]),
      h('div', { className: 'academy-bytes', 'aria-label': text.wireBytes },
        result.bytes.map((byte, index) => h('span', {
          className: `academy-byte${index === result.tamperedIndex ? ' is-changed' : ''}`,
          text: `${index}:${byte}`,
        })),
      ),
      h('p', { text: result.limitation[language] }),
    ),
  );
}

function renderFirewall(body, lesson, language, input, onChange) {
  const text = copy[language];
  const result = runExperiment('firewall', input);
  body.replaceChildren(
    h('fieldset', { className: 'academy-fieldset' },
      h('legend', { text: text.firewallConclusion }),
      [['scoped-probe', text.firewallScoped], ['general-privacy', text.firewallGeneral]].map(([value, label]) => (
        h('label', { className: 'academy-choice' },
          h('input', {
            type: 'radio', name: 'firewall-conclusion', value,
            checked: input.conclusion === value,
            onChange: () => onChange({ conclusion: value }),
          }),
          h('span', { text: label }),
        )
      )),
    ),
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      resultList([
        [text.firewallBefore, `${result.before.bits.join('')} · ${result.before.recovered}/${result.totalBits} ${text.firewallRecovered}`],
        [text.firewallAfter, `${result.after.bits.join('')} · ${result.after.recovered}/${result.totalBits} ${text.firewallRecovered}`],
      ]),
      h('p', { text: text.firewallScope }),
      h('p', { text: result.limitation[language] }),
    ),
  );
}

function renderDepth(body, lesson, language, input, onChange) {
  const text = copy[language];
  const rawLayer = Number(input.targetLayer);
  const targetLayer = Number.isInteger(rawLayer) && rawLayer >= 0 && rawLayer <= 29 ? rawLayer : 16;
  const tested = Array.isArray(input.tested) ? input.tested : [];
  const result = runExperiment('depth', { senderLayer: 18, targetLayer, tested });
  const update = value => {
    const layer = Number(value);
    const nextTested = [...new Set([...tested, layer])].sort((a, b) => a - b);
    onChange({ ...input, targetLayer: layer, tested: nextTested });
  };
  body.replaceChildren(
    h('div', { className: 'academy-field' },
      h('label', { for: 'depth-target', text: text.depthTarget }),
      h('select', {
        id: 'depth-target', className: 'academy-select', value: String(targetLayer),
        onChange: event => update(event.target.value),
      }, Array.from({ length: 30 }, (_, layer) => h('option', { value: String(layer), text: `L${layer}` }))),
    ),
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      resultList([
        [text.depthRemaining, String(result.remainingLayers)],
        [text.depthWindow, `${result.toySignalWindowPct}%`],
        [text.depthDistance, String(result.toyLayerDistance)],
        [text.depthTested, result.tested.length ? result.tested.join(', ') : '—'],
      ]),
      h('p', { text: text.depthHint }),
      h('p', { text: result.limitation[language] }),
    ),
  );
}

function renderMultislot(body, lesson, language, input, onChange) {
  const text = copy[language];
  const mode = input.mode === 'repeat' ? 'repeat' : 'k4';
  const compared = Array.isArray(input.compared) ? input.compared : [];
  const result = runExperiment('multislot', { mode, compared });
  const choose = nextMode => onChange({
    ...input,
    mode: nextMode,
    // The mode currently displayed counts as viewed when the learner switches.
    compared: [...new Set([...compared, mode, nextMode])],
  });
  body.replaceChildren(
    h('fieldset', { className: 'academy-fieldset' },
      h('legend', { text: text.multislotMode }),
      [['k4', text.multislotK4], ['repeat', text.multislotRepeat]].map(([value, label]) => (
        h('label', { className: 'academy-choice' },
          h('input', {
            type: 'radio', name: 'multislot-mode', value,
            checked: mode === value,
            onChange: () => choose(value),
          }),
          h('span', { text: label }),
        )
      )),
    ),
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      resultList([
        [text.multislotSlots, result.slots.join(' ')],
        [text.multislotDistinct, String(result.distinctValues)],
        [text.multislotBytes, String(result.matchedBytes)],
        [text.multislotToy, String(result.toyMatched)],
      ]),
      h('p', { text: text.multislotHint }),
      h('p', { text: result.limitation[language] }),
    ),
  );
}

function renderEvidenceExperiment(body, lesson, language, state, onChange) {
  const text = copy[language];
  const cards = lesson.evidence;
  const cardIndex = Number.isInteger(state.cardIndex) && state.cardIndex >= 0 && state.cardIndex < cards.length ? state.cardIndex : null;
  const choices = cardIndex === null ? [] : cards.map((card, index) => ({ index, card }));
  const answerIndex = Number.isInteger(state.answerIndex) && state.answerIndex >= 0 && state.answerIndex < cards.length
    ? state.answerIndex
    : (state.answer ? cards.findIndex(card => card === state.answer) : -1);
  const result = runExperiment('evidence', { cardIndex: cardIndex ?? -1, answer: state.answer });
  body.replaceChildren(
    h('div', { className: 'academy-field' },
      h('label', { for: 'evidence-card', text: text.evidenceChoose }),
      h('select', {
        id: 'evidence-card', className: 'academy-select', value: cardIndex === null ? '' : String(cardIndex),
        onChange: event => onChange({ cardIndex: event.target.value === '' ? null : Number(event.target.value), answer: null, answerIndex: null }),
      }, h('option', { value: '', text: '—' }), cards.map((_, index) => h('option', { value: String(index), text: text.evidenceCard(index) }))),
    ),
    cardIndex !== null && choices.length ? h('fieldset', { className: 'academy-fieldset' },
      h('legend', { text: text.evidenceCard(cardIndex) }),
      cards.map((card, index) => h('label', { className: 'academy-choice' },
        h('input', {
          type: 'radio', name: 'evidence-answer', value: String(index),
          checked: answerIndex === index,
          onChange: () => onChange({ cardIndex, answer: card, answerIndex: index }),
        }),
        h('span', {}, `${text.evidenceCard(index)} · `, statusBadge(card.status), ` · ${card.sourceRef}`),
      )),
    ) : null,
    h('div', { className: 'academy-result', 'aria-live': 'polite' },
      h('p', { text: result.matches ? `${text.evidenceMatch} ✓` : text.evidenceNoMatch }),
    ),
  );
}

function renderExperiment(body, lesson, language, state, onChange) {
  const step = lesson.steps.find(item => item.kind === 'experiment');
  const id = step.experimentId;
  const handlers = {
    vector: renderVector,
    relay: renderRelay,
    wire: renderWire,
    firewall: renderFirewall,
    evidence: renderEvidenceExperiment,
    depth: renderDepth,
    multislot: renderMultislot,
  };
  if (handlers[id]) handlers[id](body, lesson, language, state, onChange);
  else body.replaceChildren(h('p', { text: `Unsupported experiment: ${id}` }));
}

function renderEvidenceCards(container, lesson, language) {
  const text = copy[language];
  container.replaceChildren(...lesson.evidence.map((item, index) => {
    const source = h('a', {
      href: item.sourceUrl, target: '_blank', rel: 'noopener noreferrer',
      text: item.sourceRef,
    });
    return h('article', { className: 'academy-card' },
      statusBadge(item.status),
      h('p', {}, h('strong', { text: `${text.evidenceCard(index)} · ` }), source),
      h('p', { className: 'academy-limitation' }, h('strong', { text: `${text.limitation}: ` }), item.limitation[language]),
    );
  }));
}

export function createAcademyApp({
  document = globalThis.document,
  window = globalThis.window,
  platform = createPlatformAdapter({ storage: window?.localStorage ?? null }) ?? {},
  lessons = LESSON_MANIFEST,
} = {}) {
  hDocument = document;
  const progressStore = createProgressStore(platform.storage ?? null);
  const state = {
    lessonId: null,
    experiment: {},
    notice: '',
    transferMode: null,
  };
  let suppressedHash = null;

  const byId = id => document.getElementById(id);
  const elements = {
    nav: byId('academy-nav'),
    content: byId('academy-content'),
    progress: byId('academy-progress'),
    language: byId('academy-language'),
    reset: byId('academy-reset'),
    lab: byId('academy-lab-link'),
    next: byId('academy-next'),
    exportButton: byId('academy-export'),
    importButton: byId('academy-import'),
    transferPanel: byId('academy-transfer-panel'),
    transferTitle: byId('academy-transfer-title'),
    transferHelp: byId('academy-transfer-help'),
    transferLabel: byId('academy-transfer-label'),
    transferJson: byId('academy-transfer-json'),
    importFileRow: byId('academy-import-file-row'),
    importFileLabel: byId('academy-import-file-label'),
    importFile: byId('academy-import-file'),
    downloadButton: byId('academy-download'),
    applyImportButton: byId('academy-apply-import'),
    closeTransferButton: byId('academy-close-transfer'),
    transferStatus: byId('academy-transfer-status'),
  };
  const selectors = name => elements.content.querySelectorAll(`[data-${name}]`);
  const one = name => selectors(name)[0];
  const text = () => copy[progressStore.load().language];

  function setText(name, value) {
    for (const node of selectors(name)) node.textContent = value;
  }

  function lessonIdFromLocation() {
    const lesson = resolveLesson(window.location.hash, progressStore, lessons);
    state.lessonId = lesson.id;
    return lesson.id;
  }

  function currentLesson() {
    return lessons.find(lesson => lesson.id === state.lessonId) ?? lessons[0];
  }

  function importErrorMessage(language, error) {
    const c = copy[language];
    const messages = {
      'invalid-json': c.importInvalidJson,
      'unsupported-format': c.importUnsupportedFormat,
      'unsupported-version': c.importUnsupportedVersion,
      'invalid-shape': c.importInvalidShape,
    };
    return messages[error] ?? c.importInvalidShape;
  }

  function applyTransferCopy() {
    if (!elements.transferPanel) return;
    const c = copy[progressStore.load().language];
    const exportMode = state.transferMode === 'export';
    if (elements.transferTitle) {
      elements.transferTitle.textContent = exportMode ? c.transferTitleExport : c.transferTitleImport;
    }
    if (elements.transferHelp) {
      elements.transferHelp.textContent = exportMode ? c.transferHelpExport : c.transferHelpImport;
    }
  }

  function openTransfer(mode) {
    if (!elements.transferPanel) return;
    state.transferMode = mode;
    elements.transferPanel.hidden = false;
    applyTransferCopy();
    if (elements.transferStatus) elements.transferStatus.textContent = '';
    if (elements.importFileRow) elements.importFileRow.hidden = mode !== 'import';
    if (elements.downloadButton) elements.downloadButton.hidden = mode !== 'export';
    if (elements.applyImportButton) elements.applyImportButton.hidden = mode !== 'import';
    if (elements.transferJson) {
      elements.transferJson.readOnly = mode === 'export';
      if (mode === 'export') {
        elements.transferJson.value = progressStore.exportData();
        if (elements.transferStatus) {
          elements.transferStatus.textContent = copy[progressStore.load().language].exportReady;
        }
      } else {
        elements.transferJson.value = '';
        elements.transferJson.focus?.();
      }
    }
  }

  function closeTransfer() {
    state.transferMode = null;
    if (elements.transferPanel) elements.transferPanel.hidden = true;
    if (elements.transferJson) elements.transferJson.value = '';
    if (elements.transferStatus) elements.transferStatus.textContent = '';
  }

  function goExport() {
    openTransfer('export');
  }

  function goImport() {
    openTransfer('import');
  }

  function downloadExport() {
    const json = elements.transferJson?.value || progressStore.exportData();
    const language = progressStore.load().language;
    const androidBridge = window?.AndroidPocketBridge;
    if (androidBridge && typeof androidBridge.saveProgressJson === 'function') {
      try {
        const result = JSON.parse(androidBridge.saveProgressJson('neuralese-academy-progress.json', json));
        if (result?.ok) {
          if (elements.transferStatus) {
            elements.transferStatus.textContent = copy[language].exportSavedAndroid(
              result.location || 'Download/NeuraleseAcademy',
            );
          }
          return;
        }
      } catch {
        // Fall through to the browser download path when the native bridge is unavailable.
      }
    }
    try {
      const blob = new Blob([json], { type: 'application/json' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = 'neuralese-academy-progress.json';
      link.rel = 'noopener';
      document.body.append(link);
      if (typeof link.click === 'function') link.click();
      link.remove?.();
      URL.revokeObjectURL(url);
    } catch {
      // The JSON remains visible in the textarea for manual copy even if download is unavailable.
    }
    if (elements.transferStatus) {
      elements.transferStatus.textContent = copy[language].exportReady;
    }
  }

  async function loadImportFile(event) {
    const file = event.target?.files?.[0];
    if (!file) return;
    const language = progressStore.load().language;
    try {
      elements.transferJson.value = await file.text();
      if (elements.transferStatus) elements.transferStatus.textContent = copy[language].importFileLoaded;
    } catch {
      if (elements.transferStatus) elements.transferStatus.textContent = copy[language].importFileError;
    }
    if (event.target) event.target.value = '';
  }

  function prepareImportFromJson(raw) {
    const rawText = String(raw ?? '').trim();
    const language = progressStore.load().language;
    if (!rawText) {
      if (elements.transferStatus) elements.transferStatus.textContent = copy[language].importEmpty;
      return { ok: false, error: 'empty' };
    }
    const result = progressStore.importData(rawText);
    if (!result.ok) {
      if (elements.transferStatus) {
        elements.transferStatus.textContent = importErrorMessage(language, result.error);
      }
      return result;
    }
    state.experiment = {};
    const imported = result.progress;
    const importedCopy = copy[imported.language];
    const requested = imported.lastLesson
      ? lessons.find(lesson => lesson.id === imported.lastLesson)
      : null;
    const target = requested && !isLessonLocked(progressStore, requested, lessons)
      ? requested
      : firstIncompleteLesson(progressStore, lessons);
    state.lessonId = target.id;
    state.notice = importedCopy.importDone;
    state.transferMode = null;
    if (elements.transferPanel) elements.transferPanel.hidden = true;
    if (elements.transferStatus) elements.transferStatus.textContent = '';
    progressStore.setLastLesson(target.id);
    const targetHash = `#lesson/${target.id}`;
    renderLesson();
    renderSummary();
    if (window.location.hash !== targetHash) {
      suppressedHash = targetHash;
      window.location.hash = targetHash;
    }
    return { ok: true, progress: progressStore.load() };
  }

  function renderChrome() {
    const language = progressStore.load().language;
    const copyForLanguage = copy[language];
    const progress = progressStore.load();
    const current = currentLesson();
    const completedLessons = progress.completedLessons.filter(id => lessons.some(lesson => lesson.id === id));
    const percent = lessons.length ? Math.round((completedLessons.length / lessons.length) * 100) : 0;
    const missingCapabilities = ['webAssembly', 'webGL', 'webGPU', 'androidBridge']
      .filter(name => platform.capabilities && !platform.capabilities[name]);

    document.documentElement.lang = copyForLanguage.htmlLang;
    document.title = `Neuralese Academy · ${current.title[language]}`;
    for (const node of document.querySelectorAll('[data-i18n]')) node.textContent = copyForLanguage[node.dataset.i18n];
    for (const input of elements.language.querySelectorAll('input[name="language"]')) input.checked = input.value === language;
    for (const button of document.querySelectorAll('[data-action="start"]')) {
      button.textContent = completedLessons.length ? copyForLanguage.startResume : copyForLanguage.start;
    }
    for (const button of document.querySelectorAll('[data-action="reset"]')) button.textContent = copyForLanguage.reset;
    if (elements.exportButton) elements.exportButton.textContent = copyForLanguage.exportProgress;
    if (elements.importButton) elements.importButton.textContent = copyForLanguage.importProgress;
    if (elements.transferLabel) elements.transferLabel.textContent = copyForLanguage.transferJsonLabel;
    if (elements.importFileLabel) elements.importFileLabel.textContent = copyForLanguage.chooseJsonFile;
    if (elements.downloadButton) elements.downloadButton.textContent = copyForLanguage.downloadJson;
    if (elements.applyImportButton) elements.applyImportButton.textContent = copyForLanguage.applyImport;
    if (elements.closeTransferButton) elements.closeTransferButton.textContent = copyForLanguage.closeTransfer;
    if (state.transferMode) applyTransferCopy();

    const progressLabel = h('span', { className: 'academy-progress__label', text: copyForLanguage.progress });
    const progressValue = h('strong', { className: 'academy-progress__value', text: copyForLanguage.progressValue(completedLessons.length, lessons.length) });
    const progressBar = h('span', { style: `width: ${percent}%` });
    elements.progress.replaceChildren(
      progressLabel,
      progressValue,
      h('span', { className: 'academy-progress__meter', 'aria-hidden': 'true' }, progressBar),
    );

    const fallback = one('fallback');
    const fallbackMessages = [];
    if (missingCapabilities.length) fallbackMessages.push(`${copyForLanguage.fallback} (${missingCapabilities.join(', ')})`);
    if (state.notice) fallbackMessages.push(state.notice);
    fallback.hidden = fallbackMessages.length === 0;
    fallback.textContent = fallbackMessages.join(' ');

    elements.nav.replaceChildren(...lessons.map((lesson, index) => {
      const locked = isLessonLocked(progressStore, lesson, lessons);
      const link = h('a', {
        href: `#lesson/${encodeURIComponent(lesson.id)}`,
        text: `${String(index + 1).padStart(2, '0')} · ${lesson.title[language]}${locked ? ' · 🔒' : ''}`,
      });
      if (lesson.id === current.id) link.setAttribute('aria-current', 'page');
      if (completedLessons.includes(lesson.id)) link.classList.add('is-complete');
      if (locked) {
        link.classList.add('is-locked');
        link.setAttribute('aria-disabled', 'true');
        link.setAttribute('title', copyForLanguage.lessonLocked);
      }
      return link;
    }));
    elements.nav.setAttribute('aria-label', copyForLanguage.nav);
  }

  function renderLesson() {
    const language = progressStore.load().language;
    const copyForLanguage = copy[language];
    const lesson = currentLesson();
    const index = lessons.findIndex(item => item.id === lesson.id);
    const experimentStep = lesson.steps.find(step => step.kind === 'experiment');
    const checkStep = lesson.steps.find(step => step.kind === 'check');
    const conceptStep = lesson.steps.find(step => step.kind === 'concept');
    const evidenceStep = lesson.steps.find(step => step.kind === 'evidence');

    setText('lesson-meta', copyForLanguage.lessonMeta(index + 1, lessons.length));
    setText('lesson-title', lesson.title[language]);
    setText('lesson-summary', lesson.summary[language]);
    setText('concept-title', copyForLanguage.concept);
    setText('concept-text', conceptStep.text[language]);
    setText('experiment-title', copyForLanguage.experiment);
    setText('experiment-text', experimentStep.text[language]);
    setText('evidence-title', copyForLanguage.evidence);
    setText('evidence-text', evidenceStep.text[language]);
    setText('check-title', copyForLanguage.check);
    setText('check-text', checkStep.text[language]);

    const experimentState = state.experiment[lesson.id] ?? {};
    const experimentBody = one('experiment-body');
    const updateExperiment = next => {
      state.experiment[lesson.id] = next;
      state.notice = '';
      renderLesson();
      renderSummary();
    };
    const alreadyComplete = progressStore.isLessonComplete(lesson.id);
    if (!alreadyComplete) {
      const checkInput = buildCheckInput(lesson, experimentState);
      if (checkInput) {
        try {
          const checkResult = runExperiment(checkStep.check.experimentId, checkInput);
          if (checkResult?.[checkStep.check.resultKey] === checkStep.check.expected) {
            progressStore.markStep(lesson.id, checkStep.id);
          }
        } catch {
          // Invalid intermediate input stays unmarked; the text status explains what is missing.
        }
      }
    }
    const complete = progressStore.isLessonComplete(lesson.id);

    try {
      renderExperiment(experimentBody, lesson, language, experimentState, updateExperiment);
    } catch (error) {
      experimentBody.replaceChildren(h('p', { text: `Experiment unavailable: ${error.message}` }));
    }
    renderEvidenceCards(one('evidence-cards'), lesson, language);

    const checkStatus = one('check-status');
    checkStatus.textContent = complete ? copyForLanguage.checkComplete : copyForLanguage.checkPending;
    checkStatus.className = `academy-check-status ${complete ? 'is-pass' : 'is-fail'}`;

    const nextButton = elements.next.querySelector('[data-action="next"]');
    const atEnd = index === lessons.length - 1;
    nextButton.textContent = atEnd ? copyForLanguage.finish : copyForLanguage.next;
    nextButton.setAttribute('aria-label', atEnd ? copyForLanguage.checkpoint : copyForLanguage.next);
    renderChrome();
  }

  function buildCheckInput(lesson, experimentState) {
    const id = lesson.steps.find(step => step.kind === 'experiment')?.experimentId;
    if (id === 'vector') {
      return experimentState && ('x' in experimentState || 'y' in experimentState)
        ? { x: Number(experimentState.x ?? 1), y: Number(experimentState.y ?? 0), reset: experimentState.reset === true }
        : null;
    }
    if (id === 'relay') return experimentState?.comparedPaths ? { comparedPaths: experimentState.comparedPaths } : null;
    if (id === 'wire') return experimentState?.tamper === true ? { ...experimentState } : null;
    if (id === 'firewall') return experimentState?.conclusion ? { conclusion: experimentState.conclusion } : null;
    if (id === 'evidence') {
      const cards = lesson.evidence;
      const card = experimentState?.answer ?? (Number.isInteger(experimentState?.answerIndex) ? cards[experimentState.answerIndex] : null);
      return Number.isInteger(experimentState?.cardIndex) && card
        ? { cardIndex: experimentState.cardIndex, answer: card }
        : null;
    }
    if (id === 'depth') {
      return Array.isArray(experimentState?.tested)
        ? { senderLayer: 18, targetLayer: Number(experimentState.targetLayer ?? 16), tested: experimentState.tested }
        : null;
    }
    if (id === 'multislot') {
      return Array.isArray(experimentState?.compared)
        ? { mode: experimentState.mode ?? 'k4', compared: experimentState.compared }
        : null;
    }
    return null;
  }

  function renderSummary() {
    const language = progressStore.load().language;
    const copyForLanguage = copy[language];
    const progress = progressStore.load();
    const complete = progressStore.isPathComplete();
    const summary = document.querySelector('.academy-summary-panel');
    if (!summary) return;
    const children = [
      h('p', { className: 'academy-kicker', text: copyForLanguage.checkpoint }),
      h('h2', { id: 'academy-summary-title', tabindex: '-1', text: copyForLanguage.summaryTitle }),
      h('p', { text: copyForLanguage.summaryIntro }),
      h('p', { text: complete ? copyForLanguage.summaryDone : copyForLanguage.summaryPending }),
    ];
    if (complete) {
      children.push(
        h('h3', { text: copyForLanguage.summaryList }),
        h('ul', {}, lessons.map(lesson => h('li', { className: 'is-complete' }, `✓ ${lesson.title[language]} · ${copyForLanguage.passed}`))),
      );
    }
    summary.replaceChildren(...children);
  }

  function navigate(lessonId, { updateHash = true } = {}) {
    const requested = lessons.find(item => item.id === lessonId);
    const locked = Boolean(requested && isLessonLocked(progressStore, requested, lessons));
    const lesson = requested && !locked ? requested : firstIncompleteLesson(progressStore, lessons);
    state.lessonId = lesson.id;
    state.notice = locked ? copy[progressStore.load().language].lessonLocked : '';
    if (updateHash && window.location.hash !== `#lesson/${lesson.id}`) {
      window.location.hash = `#lesson/${lesson.id}`;
    }
    progressStore.setLastLesson(lesson.id);
    renderLesson();
    renderSummary();
  }

  function goStart() {
    const target = firstIncompleteLesson(progressStore, lessons);
    navigate(target.id);
    elements.content.focus({ preventScroll: true });
  }

  function goReset() {
    const removed = progressStore.reset();
    state.experiment = {};
    state.notice = removed ? copy[progressStore.load().language].resetDone : copy[progressStore.load().language].resetFailed;
    state.lessonId = lessons[0].id;
    const targetHash = `#lesson/${lessons[0].id}`;
    const needsHash = window.location.hash !== targetHash;
    renderLesson();
    renderSummary();
    if (needsHash) {
      // Browser hashchange is asynchronous; ignore the event caused by this
      // reset so it does not persist the default lesson over cleared storage.
      suppressedHash = targetHash;
      window.location.hash = targetHash;
    }
  }

  function goNext() {
    const index = lessons.findIndex(lesson => lesson.id === state.lessonId);
    const current = lessons[index];
    if (current && !isLessonComplete(progressStore, current)) {
      state.notice = copy[progressStore.load().language].checkPending;
      renderLesson();
      return;
    }
    const next = lessons[Math.min(index + 1, lessons.length - 1)];
    if (next.id === state.lessonId) {
      const summary = document.querySelector('.academy-summary-panel');
      summary?.scrollIntoView({ behavior: 'auto', block: 'start' });
      summary?.querySelector('h2')?.focus({ preventScroll: true });
      return;
    }
    if (isLessonLocked(progressStore, next, lessons)) {
      state.notice = copy[progressStore.load().language].lessonLocked;
      renderLesson();
      return;
    }
    navigate(next.id);
  }

  function configureCapabilities() {
    if (elements.lab) elements.lab.hidden = false;
  }

  function handleHashChange() {
    if (suppressedHash !== null) {
      const matches = window.location.hash === suppressedHash;
      suppressedHash = null;
      if (matches) return;
    }
    const requested = lessonFromHash(window.location.hash, lessons);
    if (requested && isLessonLocked(progressStore, requested, lessons)) {
      const lockedNotice = copy[progressStore.load().language].lessonLocked;
      const fallback = firstIncompleteLesson(progressStore, lessons);
      state.notice = lockedNotice;
      state.lessonId = fallback.id;
      progressStore.setLastLesson(fallback.id);
      const fallbackHash = `#lesson/${fallback.id}`;
      if (window.location.hash !== fallbackHash) {
        renderLesson();
        renderSummary();
        window.location.hash = fallbackHash;
      } else {
        renderLesson();
        renderSummary();
      }
      state.notice = lockedNotice;
      renderLesson();
      return;
    }
    const wasLockedNotice = state.notice === copy[progressStore.load().language].lessonLocked;
    const lessonId = lessonIdFromLocation();
    if (!wasLockedNotice) state.notice = '';
    progressStore.setLastLesson(lessonId);
    renderLesson();
    renderSummary();
  }

  const changeLanguage = language => {
    progressStore.setLanguage(language);
    renderLesson();
    renderSummary();
  };
  const languageInputs = elements.language.querySelectorAll('input[name="language"]');
  const languageFields = [elements.language, ...languageInputs];
  for (const field of languageFields) field.addEventListener('change', event => {
    if (event.target?.name === 'language') changeLanguage(event.target.value);
  });
  elements.reset.addEventListener('click', goReset);
  elements.exportButton?.addEventListener('click', goExport);
  elements.importButton?.addEventListener('click', goImport);
  elements.downloadButton?.addEventListener('click', downloadExport);
  elements.applyImportButton?.addEventListener('click', () => {
    prepareImportFromJson(elements.transferJson?.value);
  });
  elements.closeTransferButton?.addEventListener('click', closeTransfer);
  elements.importFile?.addEventListener('change', loadImportFile);
  for (const button of document.querySelectorAll('[data-action="start"]')) button.addEventListener('click', goStart);
  for (const button of document.querySelectorAll('[data-action="next"]')) button.addEventListener('click', goNext);
  if (elements.lab) {
    elements.lab.addEventListener('click', () => progressStore.setLastLesson(state.lessonId));
  }
  window.addEventListener('hashchange', handleHashChange);

  const initialState = progressStore.load();
  const requestedInitial = lessonFromHash(window.location.hash, lessons);
  const initialLesson = resolveLesson(window.location.hash, progressStore, lessons);
  state.lessonId = initialLesson.id;
  state.notice = requestedInitial && isLessonLocked(progressStore, requestedInitial, lessons)
    ? copy[progressStore.load().language].lessonLocked
    : '';
  progressStore.setLastLesson(initialLesson.id);
  if (window.location.hash !== `#lesson/${initialLesson.id}`) {
    window.location.hash = `#lesson/${initialLesson.id}`;
  }
  // Load language before the first chrome render so a saved `en` choice is applied immediately.
  void initialState;
  configureCapabilities();
  renderLesson();
  renderSummary();

  return {
    navigate,
    goStart,
    goReset,
    goNext,
    goExport,
    goImport,
    exportProgress: () => progressStore.exportData(),
    importProgress: raw => prepareImportFromJson(raw),
    getState: () => ({ ...state, language: progressStore.load().language }),
  };
}

function registerAcademyServiceWorker() {
  if (
    typeof navigator === 'undefined' ||
    typeof window === 'undefined' ||
    !('serviceWorker' in navigator) ||
    !window.isSecureContext
  ) return;
  navigator.serviceWorker.register('../sw.js').catch(() => {});
}

function bootAcademy() {
  createAcademyApp();
  registerAcademyServiceWorker();
}

if (typeof document !== 'undefined' && document.documentElement?.hasAttribute?.('data-academy-shell')) {
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', bootAcademy);
  else bootAcademy();
}
