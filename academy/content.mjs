export const EVIDENCE_STATUSES = Object.freeze(['measured (internal)', 'demo', 'formal model', 'open question']);

const hub = 'https://github.com/song-nguyet/song-nguyet.github.io/blob/main/';
const jko = 'https://github.com/song-nguyet/jko-neuralese/releases/tag/v5.0.0';
const sdk = 'https://github.com/song-nguyet/neuralese-sdk/blob/v4.2.0/README.md';
const pocketLab = 'https://github.com/song-nguyet/neuralese-pocket-lab/releases/tag/v4.0.2';
const stepKinds = ['concept', 'experiment', 'evidence', 'check'];

function lesson(id, title, summary, text, evidence, experimentId = id, resultKey = 'complete') {
  const steps = stepKinds.map(kind => ({ id: `${id}-${kind}`, kind, text: text[kind] }));
  steps.find(step => step.kind === 'experiment').experimentId = experimentId;
  steps.find(step => step.kind === 'check').check = { experimentId, resultKey, expected: true };
  return {
    id,
    version: 1,
    title,
    summary,
    steps,
    evidence,
    completion: { stepIds: [`${id}-check`] },
  };
}

export const LESSON_MANIFEST = [
  lesson('vectors',
    { vi: 'Trạng thái vectơ', en: 'Vector states' },
    { vi: 'Thông tin nào được truyền đi?', en: 'What information is being transmitted?' },
    {
      concept: {
        vi: 'Một mô hình có thể biểu diễn trạng thái bên trong bằng một dãy số gọi là vectơ.',
        en: 'A model can represent its internal state as an ordered list of numbers called a vector.',
      },
      experiment: {
        vi: 'Di chuyển một vectơ nhỏ, so sánh khoảng cách và hướng, rồi quan sát điều gì mất đi khi giảm số chiều.',
        en: 'Move a small vector, compare distance and direction, then see what is lost when you reduce its dimensions.',
      },
      evidence: {
        vi: 'Vectơ hai chiều này giúp hình dung phép đo. Các số đo trên mô hình thật có phạm vi riêng trong bảng kết quả.',
        en: 'This two-dimensional example illustrates the geometry. The results table gives the scope of measurements on real models.',
      },
      check: {
        vi: 'Thay đổi vectơ và quan sát khoảng cách thay đổi so với điểm ban đầu.',
        en: 'Change the vector and observe how its distance from the starting point changes.',
      },
    },
    [{
      status: 'demo',
      sourceUrl: `${hub}docs/superpowers/specs/2026-12-28-neuralese-academy-design.md#initial-lesson-set`,
      sourceRef: 'Academy design · 01. Vector state',
      limitation: {
        vi: 'Các tọa độ minh họa không lấy từ trạng thái của một mô hình thật.',
        en: 'The example coordinates are not taken from a real model state.',
      },
    }], 'vector'),
  lesson('relay',
    { vi: 'Tiếp sức trạng thái ẩn', en: 'Latent relay' },
    { vi: 'Trạng thái của mô hình này có thể hỗ trợ mô hình khác không?', en: 'Can one model’s state guide another?' },
    {
      concept: {
        vi: 'Hai mô hình có thể dùng những hệ tọa độ khác nhau. Cầu nối biến đổi vectơ của mô hình gửi sang biểu diễn mà mô hình nhận có thể dùng.',
        en: 'Two models can use different coordinate systems. A bridge maps the sender’s vector to a representation the receiver can use.',
      },
      experiment: {
        vi: 'Gửi cùng một trạng thái mẫu qua ba đường: truyền thẳng, biến đổi tuyến tính và mô phỏng cầu nối đã học. Dùng cùng đầu vào để so sánh.',
        en: 'Send the same fixed toy state through raw, linear, and simulated learned paths. Compare them on the same input.',
      },
      evidence: {
        vi: 'Trong C01, tỷ lệ đáp án đúng nằm trong 5 dự đoán đầu tăng từ 8,33% lên 75,0% với cầu nối Qwen2.5 → SmolLM2, trên 12 tác vụ giữ lại, mỗi tác vụ dự đoán một token.',
        en: 'In C01, Top-5 accuracy rose from 8.33% to 75.0% with the Qwen2.5 → SmolLM2 relay on 12 held-out, one-token concept tasks.',
      },
      check: {
        vi: 'So sánh đầu ra của đường truyền thẳng và cầu nối mô phỏng trên cùng một trạng thái.',
        en: 'Compare the raw and simulated learned outputs for the same state.',
      },
    },
    [
      {
        status: 'measured (internal)',
        sourceUrl: `${hub}CLAIMS.md#c01--cross-family-30-layer-relay`,
        sourceRef: 'C01 · JKO v5.0.0 · artifacts/cross_family_30layer_relay_telemetry.json',
        limitation: {
          vi: 'Đây là phép đo của nhóm dự án trên 12 tác vụ một token; kết quả không chứng minh khả năng suy luận tổng quát và chưa được tái lập độc lập.',
          en: 'This is an author-run measurement on 12 one-token tasks, without evidence of general reasoning or independent reproduction.',
        },
      },
      {
        status: 'demo',
        sourceUrl: jko,
        sourceRef: 'JKO v5.0.0 · Qwen2.5 → SmolLM2 relay release',
        limitation: {
          vi: 'Bài học chỉ minh họa cách so sánh. Các giá trị mẫu được đặt sẵn và không dùng trọng số từ bản phát hành.',
          en: 'The lesson illustrates the comparison with fixed toy values and does not use the release weights.',
        },
      },
    ]),
  lesson('wire',
    { vi: 'Khung dữ liệu NTP', en: 'NTP wire frames' },
    { vi: 'Một trạng thái được đóng gói để truyền đi như thế nào?', en: 'How does a state become a packet?' },
    {
      concept: {
        vi: 'Khung dữ liệu quy định cách sắp xếp các byte để bên nhận biết đâu là tiêu đề và đâu là nội dung.',
        en: 'A frame defines the byte layout so a receiver can distinguish the header from the payload.',
      },
      experiment: {
        vi: 'Xem bố cục khung mẫu 52 hoặc 76 byte. Thay đổi một byte và quan sát bộ mô phỏng từ chối khung đã sửa.',
        en: 'Inspect the layout of a 52- or 76-byte example. Change one byte and observe the simulator reject the modified frame.',
      },
      evidence: {
        vi: 'Tài liệu SDK mô tả các phiên bản NTP. Pocket Lab có trình kiểm tra riêng dùng các vectơ kiểm thử đã công bố.',
        en: 'The SDK documents the NTP versions. Pocket Lab has a separate inspector that uses published test vectors.',
      },
      check: {
        vi: 'Xác định khung mô phỏng nào được chấp nhận trước và sau khi thay một byte.',
        en: 'Identify whether the simulated frame is accepted before and after a byte is changed.',
      },
    },
    [
      {
        status: 'demo',
        sourceUrl: sdk,
        sourceRef: 'Neuralese SDK v4.2.0 · NTP frame documentation',
        limitation: {
          vi: 'Mô phỏng giúp đọc bố cục khung; nó không kiểm thử sự tuân thủ NTP hay bảo đảm an toàn mật mã.',
          en: 'The simulator illustrates frame layout; it does not test NTP conformance or establish cryptographic security.',
        },
      },
      {
        status: 'demo',
        sourceUrl: pocketLab,
        sourceRef: 'Pocket Lab v4.0.2 · offline NTP inspector',
        limitation: {
          vi: 'Trình kiểm tra là công cụ trong bản phát hành của dự án, không phải báo cáo kiểm toán độc lập.',
          en: 'The inspector is a tool in the project’s release, not an independent audit report.',
        },
      },
    ]),
  lesson('firewall',
    { vi: 'Tường lửa SSPJ và giới hạn', en: 'The SSPJ firewall and its limits' },
    { vi: 'Một phép thử kênh ẩn cho ta biết điều gì?', en: 'What does a covert-channel probe tell us?' },
    {
      concept: {
        vi: 'Một vectơ có thể mang tín hiệu dự kiến cùng tín hiệu ngoài dự kiến. Phép thử kiểm tra liệu một tín hiệu ẩn cụ thể còn đọc được sau khi lọc hay không.',
        en: 'A vector can carry both intended and unintended signals. A probe checks whether a specific hidden signal can still be read after filtering.',
      },
      experiment: {
        vi: 'Trong minh họa 8-bit đơn giản hóa này (không phải phép thử C02 16-bit), hãy so sánh số bit ẩn đọc được trước và sau khi lọc với cùng một đầu vào mẫu.',
        en: 'In this simplified 8-bit illustration (not the measured 16-bit C02 probe), compare the recovery of hidden bits before and after filtering the same toy input.',
      },
      evidence: {
        vi: 'Trong phép thử nội bộ C02, độ chính xác đọc bit giảm từ 98,54% xuống 49,71%, gần mức đoán ngẫu nhiên của phép thử đó.',
        en: 'In the internal C02 probe, bit recovery accuracy fell from 98.54% to 49.71%, near chance for that probe.',
      },
      check: {
        vi: 'Chọn kết luận phù hợp với phép thử đã thực hiện và nêu giới hạn của nó.',
        en: 'Identify the conclusion supported by this probe and its limitation.',
      },
    },
    [{
      status: 'measured (internal)',
      sourceUrl: `${hub}CLAIMS.md#c02--sspj-covert-bit-probe`,
      sourceRef: 'C02 · JKO v5.0.0 · synthetic 16-bit SSPJ probe',
      limitation: {
        vi: 'Một phép thử tổng hợp của nhóm dự án, trong một mô hình đe dọa cụ thể. Kết quả không chứng minh quyền riêng tư chung hay loại trừ mọi kênh ẩn.',
        en: 'One author-run synthetic probe under a specific threat model. The result establishes neither general privacy nor the absence of all covert channels.',
      },
    }]),
  lesson('evidence',
    { vi: 'Đọc thẻ bằng chứng', en: 'Reading evidence cards' },
    { vi: 'Làm sao biết một con số nói lên điều gì?', en: 'How do we know what a number means?' },
    {
      concept: {
        vi: 'Hãy đọc trạng thái, nguồn, phiên bản và giới hạn cùng với kết quả. Tái chạy nội bộ và tái lập độc lập là hai việc khác nhau.',
        en: 'Read the status, source, version, and limitation alongside the result. An internal rerun and an independent reproduction are different things.',
      },
      experiment: {
        vi: 'Đọc ba thẻ rồi phân loại: đo nội bộ, minh họa, mô hình hình thức hoặc câu hỏi mở.',
        en: 'Read three cards and classify them as internal measurement, demo, formal model, or open question.',
      },
      evidence: {
        vi: 'Dùng bảng kết quả tiếng Việt hoặc tiếng Anh để đọc số đo, rồi đối chiếu mã tuyên bố với sổ bằng chứng và quy trình chạy lại.',
        en: 'Use the Vietnamese or English results table, then match the claim ID to the evidence ledger and rerun instructions.',
      },
      check: {
        vi: 'Ghép trạng thái với đúng nguồn và giới hạn trên thẻ.',
        en: 'Match the evidence status with the card’s source and limitation.',
      },
    },
    [
      {
        status: 'measured (internal)',
        sourceUrl: `${hub}MEASURED.md`,
        sourceRef: 'MEASURED.md · C01–C04 results table',
        limitation: {
          vi: 'Các số đo được nhóm dự án báo cáo trong phạm vi các tác vụ được liệt kê; chưa có tái lập độc lập cho các kết quả này.',
          en: 'The project reports these numbers for the listed tasks; these results have not been independently reproduced.',
        },
      },
      {
        status: 'formal model',
        sourceUrl: `${hub}MEASURED.vi.md`,
        sourceRef: 'MEASURED.vi.md · C11 AXIOM-SHARK',
        limitation: {
          vi: 'Các kết quả hình thức áp dụng cho hệ tổng hợp, không phải bằng chứng thực nghiệm về mô hình ngôn ngữ thật.',
          en: 'The formal results apply to synthetic systems and are not empirical evidence about real language models.',
        },
      },
      {
        status: 'open question',
        sourceUrl: `${hub}REPRO.md`,
        sourceRef: 'REPRO.md · pinned internal reproduction of C01–C04',
        limitation: {
          vi: 'Quy trình chạy lại kiểm tra đầu vào cố định. Việc các nhóm độc lập có thu được cùng kết quả hay không vẫn là câu hỏi mở.',
          en: 'The rerun checks pinned inputs. Whether independent groups obtain the same results remains an open question.',
        },
      },
    ], 'evidence', 'matches'),
];

function nonEmptyText(value) {
  return typeof value === 'string' && value.trim().length > 0;
}

function isHttpsUrl(value) {
  if (!nonEmptyText(value)) return false;
  try {
    return new URL(value).protocol === 'https:';
  } catch {
    return false;
  }
}

export function validateLessonManifest(lessons) {
  const errors = [];

  function requireBilingual(text, path) {
    for (const language of ['vi', 'en']) {
      if (!nonEmptyText(text?.[language])) errors.push(`${path}.${language} must be non-empty text`);
    }
  }

  function requireUniqueId(id, ids, path) {
    if (!nonEmptyText(id)) errors.push(`${path} must be a non-empty ID`);
    else if (ids.has(id)) errors.push(`${path} duplicates ID ${id}`);
    else ids.add(id);
  }

  if (!Array.isArray(lessons) || !lessons.length) return ['Manifest must contain at least one lesson'];

  const lessonIds = new Set();
  for (const [index, entry] of lessons.entries()) {
    const path = `lessons[${index}]`;
    requireUniqueId(entry?.id, lessonIds, `${path}.id`);
    if (!Number.isInteger(entry?.version) || entry.version < 1) errors.push(`${path}.version must be a positive integer`);
    requireBilingual(entry?.title, `${path}.title`);
    requireBilingual(entry?.summary, `${path}.summary`);

    const stepIds = new Set();
    const checkIds = new Set();
    if (!Array.isArray(entry?.steps) || !entry.steps.length) errors.push(`${path}.steps must be non-empty`);
    else {
      for (const [index, step] of entry.steps.entries()) {
        const stepPath = `${path}.steps[${index}]`;
        requireUniqueId(step?.id, stepIds, `${stepPath}.id`);
        if (!stepKinds.includes(step?.kind)) errors.push(`${stepPath}.kind is unsupported`);
        if (step?.kind === 'check') checkIds.add(step.id);
        requireBilingual(step?.text, `${stepPath}.text`);
      }
    }

    if (!Array.isArray(entry?.evidence) || !entry.evidence.length) errors.push(`${path}.evidence must be non-empty`);
    else {
      for (const [index, item] of entry.evidence.entries()) {
        const itemPath = `${path}.evidence[${index}]`;
        if (!EVIDENCE_STATUSES.includes(item?.status)) errors.push(`${itemPath}.status is unsupported`);
        if (!isHttpsUrl(item?.sourceUrl)) {
          errors.push(`${itemPath}.sourceUrl must be an HTTPS URL`);
        }
        if (!nonEmptyText(item?.sourceRef)) errors.push(`${itemPath}.sourceRef must be non-empty text`);
        requireBilingual(item?.limitation, `${itemPath}.limitation`);
      }
    }

    const requiredIds = entry?.completion?.stepIds;
    if (!Array.isArray(requiredIds) || !requiredIds.length) errors.push(`${path}.completion.stepIds must be non-empty`);
    else {
      const completionIds = new Set();
      for (const [index, id] of requiredIds.entries()) {
        const idPath = `${path}.completion.stepIds[${index}]`;
        requireUniqueId(id, completionIds, idPath);
        if (!checkIds.has(id)) errors.push(`${idPath} must refer to a check in this lesson`);
      }
    }
  }
  return errors;
}
