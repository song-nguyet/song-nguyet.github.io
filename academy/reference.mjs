import { EVIDENCE_STATUSES, LESSON_MANIFEST } from './content.mjs';

export const GLOSSARY = Object.freeze([
  {
    id: 'neuralese',
    term: { vi: 'Neuralese', en: 'Neuralese' },
    definition: {
      vi: 'Cách gọi trong hệ sinh thái này cho việc trao đổi trạng thái ẩn dạng vectơ giữa các mô hình hoặc tác nhân, thay vì chỉ gửi văn bản.',
      en: 'This ecosystem’s name for exchanging latent vector states between models or agents instead of only sending text.',
    },
  },
  {
    id: 'latent-vector',
    term: { vi: 'Vectơ ẩn', en: 'Latent vector' },
    definition: {
      vi: 'Một dãy số biểu diễn trạng thái bên trong của mô hình tại một thời điểm; các tọa độ không nhất thiết có ý nghĩa đọc được trực tiếp.',
      en: 'An ordered list of numbers representing a model’s internal state at a point in time; its coordinates are not necessarily directly readable.',
    },
  },
  {
    id: 'relay',
    term: { vi: 'Tiếp sức ẩn', en: 'Latent relay' },
    definition: {
      vi: 'Một mô hình gửi trạng thái ẩn sang mô hình khác, thường qua một ánh xạ hoặc cầu nối, để mô hình nhận tiếp tục xử lý.',
      en: 'One model sends a latent state to another, often through a mapping or bridge, so the receiver can continue processing.',
    },
  },
  {
    id: 'ntp',
    term: { vi: 'Khung NTP', en: 'NTP frame' },
    definition: {
      vi: 'Định dạng gói nhị phân có độ dài cố định (52 hoặc 76 byte tùy phiên bản) với tiêu đề, tải trọng và phần xác thực; dùng để mô tả cách đóng gói trạng thái.',
      en: 'A fixed-length binary packet format (52 or 76 bytes depending on version) with header, payload, and authentication; it describes how a state is framed.',
    },
  },
  {
    id: 'sspj',
    term: { vi: 'Tường lửa SSPJ', en: 'SSPJ firewall' },
    definition: {
      vi: 'Một phép lọc hoặc phòng thủ nhằm làm giảm tín hiệu ẩn ngoài dự kiến; hiệu quả phải được đo trong một mô hình đe dọa cụ thể, không phải bảo đảm chung.',
      en: 'A filter or defense intended to reduce unintended hidden signals; its effect must be measured under a specific threat model, not treated as a universal guarantee.',
    },
  },
  {
    id: 'tuned-lens',
    term: { vi: 'Tuned Lens', en: 'Tuned Lens' },
    definition: {
      vi: 'Kỹ thuật dùng các phép chiếu đã hiệu chỉnh để đọc dự đoán token sớm hơn trong các tầng của mô hình.',
      en: 'A technique using calibrated projections to read token predictions earlier across a model’s layers.',
    },
  },
  {
    id: 'top-k',
    term: { vi: 'Top-1 / Top-5', en: 'Top-1 / Top-5' },
    definition: {
      vi: 'Tỷ lệ đáp án đúng nằm trong 1 hoặc 5 dự đoán đứng đầu; luôn cần đi kèm số tác vụ và tập dữ liệu được đo.',
      en: 'The share of correct answers among the first 1 or 5 predictions; always report the number of tasks and the data split alongside it.',
    },
  },
  {
    id: 'matched-budget',
    term: { vi: 'Ngân sách khớp', en: 'Matched budget' },
    definition: {
      vi: 'So sánh công bằng khi số byte tải trọng, số lời gọi mô hình và chi phí tính toán của hai phương án được giữ tương đương.',
      en: 'A fair comparison in which payload bytes, model calls, and receiver compute are held equivalent between two options.',
    },
  },
  {
    id: 'evidence-status',
    term: { vi: 'Trạng thái bằng chứng', en: 'Evidence status' },
    definition: {
      vi: 'Nhãn phân loại như đo nội bộ, minh họa, mô hình hình thức hoặc câu hỏi mở; nhãn phải đi cùng nguồn và giới hạn.',
      en: 'A category label such as internal measurement, demo, formal model, or open question; it must travel with source and limitation.',
    },
  },
  {
    id: 'independent-reproduction',
    term: { vi: 'Tái lập độc lập', en: 'Independent reproduction' },
    definition: {
      vi: 'Một nhóm không phải tác giả chạy lại quy trình từ bản phát hành công khai và báo cáo kết quả; lượt tự chạy lại của tác giả không tính là độc lập.',
      en: 'A non-author group reruns the recipe from a public release and reports its result; an author’s own rerun does not count as independent.',
    },
  },
  {
    id: 'layer-position',
    term: { vi: 'Vị trí tầng', en: 'Layer position' },
    definition: {
      vi: 'Tầng nhận hoặc tầng gửi trong mạng nhiều tầng; vị trí này thay đổi lượng tính toán còn lại và cách tín hiệu được dùng.',
      en: 'The sender or receiver layer in a deep network; its position changes how much computation remains and how the signal is used.',
    },
  },
]);

const copy = {
  vi: {
    title: 'Thuật ngữ & Bằng chứng',
    lede: 'Tra nhanh các thuật ngữ Neuralese và duyệt các thẻ bằng chứng của bảy bài học, luôn kèm trạng thái, nguồn và giới hạn.',
    back: '← Về Academy',
    appendix: 'Phụ lục nâng cao',
    lab: 'Phòng thí nghiệm',
    searchLabel: 'Tìm kiếm',
    searchPlaceholder: 'Tìm thuật ngữ hoặc bằng chứng…',
    statusLabel: 'Trạng thái bằng chứng',
    allStatuses: 'Tất cả',
    glossary: 'Thuật ngữ',
    claims: 'Thẻ bằng chứng',
    claimsNote: 'Các thẻ dưới đây được trích từ bảy bài Academy; nhãn trạng thái luôn đi cùng nguồn và giới hạn.',
    noGlossary: 'Không có thuật ngữ phù hợp.',
    noClaims: 'Không có thẻ bằng chứng phù hợp.',
    source: 'Nguồn',
    limitation: 'Giới hạn',
    fromLesson: 'Từ bài',
    footer: 'Academy · Advanced appendix',
  },
  en: {
    title: 'Glossary & claims',
    lede: 'Look up Neuralese terms and browse the evidence cards from all seven lessons, always with status, source, and limitation.',
    back: '← Back to Academy',
    appendix: 'Advanced appendix',
    lab: 'Explore the lab',
    searchLabel: 'Search',
    searchPlaceholder: 'Search terms or evidence…',
    statusLabel: 'Evidence status',
    allStatuses: 'All',
    glossary: 'Glossary',
    claims: 'Evidence cards',
    claimsNote: 'These cards come from the seven Academy lessons; each status label travels with its source and limitation.',
    noGlossary: 'No matching glossary terms.',
    noClaims: 'No matching evidence cards.',
    source: 'Source',
    limitation: 'Limitation',
    fromLesson: 'From lesson',
    footer: 'Academy · Advanced appendix',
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

let language = 'vi';
let search = '';
let statusFilter = '';
try {
  const saved = JSON.parse(globalThis.localStorage?.getItem('neuralese.academy.progress.v1') ?? 'null');
  if (saved?.language === 'en') language = 'en';
} catch {
  language = 'vi';
}

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function allClaims() {
  return LESSON_MANIFEST.flatMap(lesson => lesson.evidence.map(item => ({
    lessonId: lesson.id,
    lessonTitle: lesson.title[language],
    ...item,
  })));
}

function matchesSearch(...values) {
  if (!search) return true;
  const needle = search.toLocaleLowerCase();
  return values.some(value => String(value).toLocaleLowerCase().includes(needle));
}

function badge(status) {
  const span = node('span', `academy-status academy-status--${slug(status)}`);
  const icon = node('span', '', statusIcons[status] ?? '•');
  icon.setAttribute('aria-hidden', 'true');
  span.append(icon, document.createTextNode(` ${status}`));
  return span;
}

function render() {
  const text = copy[language];
  document.documentElement.lang = language;
  document.title = `${text.title} · Neuralese Academy`;
  document.getElementById('reference-title').textContent = text.title;
  document.getElementById('reference-lede').textContent = text.lede;
  document.getElementById('reference-back').textContent = text.back;
  document.getElementById('reference-appendix').textContent = text.appendix;
  document.getElementById('reference-lab').textContent = text.lab;
  document.getElementById('reference-search-label').textContent = text.searchLabel;
  document.getElementById('reference-search').setAttribute('placeholder', text.searchPlaceholder);
  document.getElementById('reference-status-label').textContent = text.statusLabel;
  document.getElementById('glossary-heading').textContent = text.glossary;
  document.getElementById('claims-heading').textContent = text.claims;
  document.getElementById('claims-note').textContent = text.claimsNote;
  for (const input of document.querySelectorAll('input[name="reference-language"]')) input.checked = input.value === language;
  const statusSelect = document.getElementById('reference-status');
  const statusOptions = [node('option', '', text.allStatuses)];
  statusOptions[0].value = '';
  for (const status of EVIDENCE_STATUSES) {
    const option = node('option', '', status);
    option.value = status;
    statusOptions.push(option);
  }
  statusSelect.replaceChildren(...statusOptions);
  statusSelect.value = statusFilter;

  const glossaryContainer = document.getElementById('reference-glossary');
  const glossaryEntries = GLOSSARY.filter(entry => matchesSearch(
    entry.term.vi, entry.term.en, entry.definition.vi, entry.definition.en,
  ));
  glossaryContainer.replaceChildren(...(glossaryEntries.length ? glossaryEntries.map(entry => {
    const card = node('article', 'academy-card');
    card.append(node('h3', '', entry.term[language]), node('p', '', entry.definition[language]));
    return card;
  }) : [node('p', '', text.noGlossary)]));

  const claims = allClaims().filter(item => (
    (!statusFilter || item.status === statusFilter) &&
    matchesSearch(item.status, item.sourceRef, item.limitation.vi, item.limitation.en, item.lessonTitle)
  ));
  const claimsContainer = document.getElementById('reference-claims');
  claimsContainer.replaceChildren(...(claims.length ? claims.map(item => {
    const card = node('article', 'academy-card');
    const source = node('a', '', item.sourceRef);
    source.href = item.sourceUrl;
    source.target = '_blank';
    source.rel = 'noopener noreferrer';
    const sourceLine = node('p');
    sourceLine.append(node('strong', '', `${text.source}: `), source);
    card.append(
      badge(item.status),
      node('p', '', `${text.fromLesson}: ${item.lessonTitle}`),
      sourceLine,
      node('p', 'academy-limitation', `${text.limitation}: ${item.limitation[language]}`),
    );
    return card;
  }) : [node('p', '', text.noClaims)]));
}

function boot() {
  const searchInput = document.getElementById('reference-search');
  const statusSelect = document.getElementById('reference-status');
  searchInput.addEventListener('input', event => {
    search = event.target.value.trim();
    render();
  });
  statusSelect.addEventListener('change', event => {
    statusFilter = event.target.value;
    render();
  });
  document.getElementById('reference-language').addEventListener('change', event => {
    if (event.target?.name === 'reference-language') {
      language = event.target.value === 'en' ? 'en' : 'vi';
      render();
    }
  });
  render();
}

if (typeof document !== 'undefined' && document.getElementById('reference-title')) boot();
