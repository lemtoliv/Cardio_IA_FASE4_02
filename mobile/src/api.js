import { Platform } from 'react-native';

/**
 * URL padrão do backend Flask:
 * - Emulador Android: http://10.0.2.2:5000
 * - Simulador iOS / Web: http://localhost:5000
 * - Celular físico (Expo Go): altere para o IP da sua máquina na rede Wi-Fi (ex.: http://192.168.0.15:5000)
 */
export const DEFAULT_API_URL =
  Platform.OS === 'android' ? 'http://10.0.2.2:5000' : 'http://localhost:5000';

export async function checkApiHealth(baseUrl) {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const response = await fetch(`${cleanUrl}/api/health`, { method: 'GET' });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status}`);
  }
  return response.json();
}

export async function predictChestXray(baseUrl, imageAsset) {
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  const formData = new FormData();

  const uri = imageAsset.uri;
  const filename = imageAsset.fileName || uri.split('/').pop() || 'radiografia.png';
  const ext = filename.split('.').pop()?.toLowerCase();
  const mimeType = ext === 'jpg' || ext === 'jpeg' ? 'image/jpeg' : 'image/png';

  if (Platform.OS === 'web') {
    const res = await fetch(uri);
    const blob = await res.blob();
    formData.append('image', blob, filename);
  } else {
    formData.append('image', {
      uri,
      name: filename,
      type: mimeType,
    });
  }

  const response = await fetch(`${cleanUrl}/api/predict`, {
    method: 'POST',
    body: formData,
    headers: {
      Accept: 'application/json',
    },
  });

  const data = await response.json();
  if (!response.ok) {
    throw new Error(data.error || 'Erro ao classificar imagem no servidor.');
  }
  return data;
}
