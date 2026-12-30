import { LESSON_MANIFEST } from './content.mjs';

const evidenceCards = LESSON_MANIFEST.find(lesson => lesson.id === 'evidence').evidence;

function vector({ x = 1, y = 0, reset = false }) {
  const baseline = [1, 0];
  const [horizontal, vertical] = reset ? baseline : [x, y];
  if (!Number.isFinite(horizontal) || !Number.isFinite(vertical)) {
    throw new TypeError('Vector coordinates must be finite numbers');
  }

  const distance = Math.hypot(horizontal - baseline[0], vertical - baseline[1]);
  return {
    baseline,
    vector: [horizontal, vertical],
    distance,
    directionDegrees: horizontal === 0 && vertical === 0 ? null : Math.atan2(vertical, horizontal) * 180 / Math.PI,
    projection: [horizontal],
    complete: distance > 0,
  };
}

function relay({ comparedPaths = [] }) {
  return {
    status: 'demo',
    sender: [1, 2],
    paths: { raw: [1, 2], linear: [2, 1], learned: [2, 0] },
    complete: Array.isArray(comparedPaths) && comparedPaths.includes('raw') && comparedPaths.includes('learned'),
  };
}

// The learner's identification of the frame state before and after the one-byte change.
const WIRE_ACCEPTED_ANSWER = Object.freeze({ before: 'accepted', after: 'rejected' });

function wire({ frameSize = 52, tamper = false, byteIndex, answer }) {
  if (frameSize !== 52 && frameSize !== 76) {
    throw new RangeError('The lesson supports 52- and 76-byte example frames');
  }

  const headerLength = frameSize === 52 ? 28 : 44;
  const tagOffset = headerLength + 16;
  const sections = [
    { id: 'header', offset: 0, length: headerLength },
    { id: 'payload', offset: headerLength, length: 16 },
    { id: 'tag', offset: tagOffset, length: frameSize - tagOffset },
  ];
  // The byte values are placeholders. Verification is exact equality with the lesson fixture.
  const fixture = Array.from({ length: frameSize }, (_, index) => index);
  const bytes = [...fixture];
  let tamperedIndex = null;
  if (tamper === true) {
    tamperedIndex = byteIndex ?? headerLength;
    if (!Number.isInteger(tamperedIndex) || tamperedIndex < 0 || tamperedIndex >= frameSize) {
      throw new RangeError('The changed byte must be inside the example frame');
    }
    bytes[tamperedIndex] += 1;
  }

  const accepted = bytes.every((byte, index) => byte === fixture[index]);
  // The lesson asks the learner to identify the untampered state before the change
  // and the tampered state after it; display fields still reflect the fixture.
  const identified = Boolean(answer) &&
    answer.before === WIRE_ACCEPTED_ANSWER.before &&
    answer.after === WIRE_ACCEPTED_ANSWER.after;
  return {
    status: 'demo',
    frameSize,
    sections,
    bytes,
    tamperedIndex,
    verification: accepted ? 'accepted' : 'rejected',
    limitation: {
      vi: 'Mô phỏng giáo dục chỉ so sánh với các byte mẫu. Hãy dùng SDK và trình kiểm tra NTP để kiểm tra sự tuân thủ trong ứng dụng thực tế.',
      en: 'This educational simulator only compares example bytes. Use the SDK and NTP inspector for production conformance checks.',
    },
    complete: !accepted && identified,
  };
}

function firewall({ conclusion }) {
  const hiddenBits = [1, 0, 1, 1, 0, 0, 1, 0];
  const afterBits = [0, 0, 0, 0, 0, 0, 0, 0];
  const recoveredAfter = afterBits.filter((bit, index) => bit === hiddenBits[index]).length;
  return {
    status: 'demo',
    totalBits: hiddenBits.length,
    before: { bits: hiddenBits, recovered: hiddenBits.length },
    after: { bits: afterBits, recovered: recoveredAfter },
    scope: {
      simplifiedBits: hiddenBits.length,
      measuredProbe: 'C02 16-bit synthetic probe',
    },
    limitation: {
      vi: 'Đây là minh họa 8-bit đơn giản hóa, tách biệt với phép thử C02 16-bit đo được ở thẻ bằng chứng; chỉ áp dụng cho phép thử và tín hiệu ẩn mẫu này, không chứng minh quyền riêng tư chung hay loại trừ các kênh ẩn khác.',
      en: 'This is a simplified 8-bit illustration, distinct from the measured 16-bit C02 probe on the evidence card; it applies to this specific probe and hidden signal and does not establish general privacy or rule out other covert channels.',
    },
    complete: conclusion === 'scoped-probe',
  };
}

function evidence({ cardIndex, answer }) {
  const card = Number.isInteger(cardIndex) ? evidenceCards[cardIndex] : undefined;
  return {
    matches: Boolean(card && answer && answer.status === card.status &&
      answer.sourceUrl === card.sourceUrl && answer.sourceRef === card.sourceRef &&
      answer.limitation?.vi === card.limitation.vi && answer.limitation?.en === card.limitation.en),
  };
}

export const EXPERIMENTS = Object.freeze({ vector, relay, wire, firewall, evidence });

export class UnknownExperimentError extends Error {
  constructor(id) {
    super(`Unknown experiment: ${String(id)}`);
    this.name = 'UnknownExperimentError';
    this.experimentId = id;
  }
}

export function runExperiment(id, input = {}) {
  if (typeof id !== 'string' || !Object.prototype.hasOwnProperty.call(EXPERIMENTS, id)) {
    throw new UnknownExperimentError(id);
  }
  return EXPERIMENTS[id](input);
}
