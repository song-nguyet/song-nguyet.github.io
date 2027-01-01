import { runExperiment } from './experiments.mjs';

const copy = {
  vi: {
    title: 'Phụ lục nâng cao: vị trí tầng',
    lede: 'Khám phá cách vị trí tầng nhận thay đổi số tầng còn lại trong một mô hình mẫu 30 tầng. Đây là công cụ khám phá, không phải phép đo mô hình thật.',
    back: '← Về Academy',
    reference: 'Thuật ngữ & Bằng chứng',
    lab: 'Phòng thí nghiệm',
    explorerTitle: 'Bảng tầng mẫu',
    targetLabel: 'Tầng nhận (0–29)',
    senderLabel: 'Tầng gửi (0–29)',
    remainingLabel: 'Số tầng còn lại sau tầng nhận',
    windowLabel: 'Cửa sổ tín hiệu mẫu',
    distanceLabel: 'Khoảng cách tầng gửi–nhận',
    scope: 'Mô hình 30 tầng chỉ là đồ họa; cửa sổ tín hiệu là công thức mẫu, không phải phép đo với trọng số mô hình thật. Xem thẻ bằng chứng C39/C45/C46 trong Academy.',
    footer: 'Academy · Glossary & claims',
  },
  en: {
    title: 'Advanced appendix: layer position',
    lede: 'Explore how the receiver layer changes the remaining computation in a toy 30-layer model. This is an exploration tool, not a real model measurement.',
    back: '← Back to Academy',
    reference: 'Glossary & claims',
    lab: 'Explore the lab',
    explorerTitle: 'Toy layer explorer',
    targetLabel: 'Receiver layer (0–29)',
    senderLabel: 'Sender layer (0–29)',
    remainingLabel: 'Layers remaining after receiver layer',
    windowLabel: 'Toy signal window',
    distanceLabel: 'Sender–receiver layer distance',
    scope: 'The 30-layer model is a diagram; the signal window is a toy formula, not a measurement with real model weights. See the C39/C45/C46 evidence cards in the Academy.',
    footer: 'Academy · Glossary & claims',
  },
};

let language = 'vi';
try {
  const saved = JSON.parse(globalThis.localStorage?.getItem('neuralese.academy.progress.v1') ?? 'null');
  if (saved?.language === 'en') language = 'en';
} catch {
  language = 'vi';
}

function optionList() {
  return Array.from({ length: 30 }, (_, layer) => {
    const option = document.createElement('option');
    option.value = String(layer);
    option.textContent = `L${layer}`;
    return option;
  });
}

function render() {
  const text = copy[language];
  document.documentElement.lang = language;
  document.title = `Advanced appendix · Neuralese Academy`;
  document.getElementById('appendix-title').textContent = text.title;
  document.getElementById('appendix-lede').textContent = text.lede;
  document.getElementById('appendix-back').textContent = text.back;
  document.getElementById('appendix-reference').textContent = text.reference;
  document.getElementById('appendix-lab').textContent = text.lab;
  document.getElementById('appendix-explorer-title').textContent = text.explorerTitle;
  document.getElementById('appendix-target-label').textContent = text.targetLabel;
  document.getElementById('appendix-sender-label').textContent = text.senderLabel;
  document.getElementById('appendix-remaining-label').textContent = text.remainingLabel;
  document.getElementById('appendix-window-label').textContent = text.windowLabel;
  document.getElementById('appendix-distance-label').textContent = text.distanceLabel;
  document.getElementById('appendix-scope').textContent = text.scope;
  for (const input of document.querySelectorAll('input[name="appendix-language"]')) input.checked = input.value === language;
  const target = Number(document.getElementById('appendix-target').value || 16);
  const sender = Number(document.getElementById('appendix-sender').value || 18);
  const result = runExperiment('depth', { senderLayer: sender, targetLayer: target });
  document.getElementById('appendix-remaining').textContent = String(result.remainingLayers);
  document.getElementById('appendix-window').textContent = `${result.toySignalWindowPct}%`;
  document.getElementById('appendix-distance').textContent = String(result.toyLayerDistance);
}

function boot() {
  const target = document.getElementById('appendix-target');
  const sender = document.getElementById('appendix-sender');
  target.replaceChildren(...optionList());
  sender.replaceChildren(...optionList());
  target.value = '16';
  sender.value = '18';
  target.addEventListener('change', render);
  sender.addEventListener('change', render);
  document.getElementById('appendix-language').addEventListener('change', event => {
    if (event.target?.name === 'appendix-language') {
      language = event.target.value === 'en' ? 'en' : 'vi';
      render();
    }
  });
  render();
}

if (typeof document !== 'undefined' && document.getElementById('appendix-title')) boot();
