import React, { useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  Image,
  SafeAreaView,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  TouchableOpacity,
  View,
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import * as ImagePicker from 'expo-image-picker';
import { checkApiHealth, DEFAULT_API_URL, predictChestXray } from './src/api';

export default function App() {
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  const [apiStatus, setApiStatus] = useState(null);
  const [selectedImage, setSelectedImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  async function handleCheckServer() {
    try {
      const data = await checkApiHealth(apiUrl);
      setApiStatus(`Online (${data.inference_mode})`);
    } catch (err) {
      setApiStatus('Offline');
      Alert.alert(
        'Servidor indisponível',
        `Não foi possível conectar em ${apiUrl}.\nVerifique se o backend Flask está rodando e se o IP está correto.`
      );
    }
  }

  async function pickImageFromGallery() {
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      Alert.alert('Permissão necessária', 'Permita acesso à galeria para escolher uma radiografia.');
      return;
    }

    const pickerResult = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsEditing: true,
      quality: 0.95,
    });

    if (!pickerResult.canceled && pickerResult.assets?.length > 0) {
      setSelectedImage(pickerResult.assets[0]);
      setResult(null);
    }
  }

  async function captureImageFromCamera() {
    const permission = await ImagePicker.requestCameraPermissionsAsync();
    if (!permission.granted) {
      Alert.alert('Permissão necessária', 'Permita acesso à câmera para fotografar o exame.');
      return;
    }

    const cameraResult = await ImagePicker.launchCameraAsync({
      allowsEditing: true,
      quality: 0.95,
    });

    if (!cameraResult.canceled && cameraResult.assets?.length > 0) {
      setSelectedImage(cameraResult.assets[0]);
      setResult(null);
    }
  }

  async function handleAnalyze() {
    if (!selectedImage) return;
    setLoading(true);
    setResult(null);
    try {
      const prediction = await predictChestXray(apiUrl, selectedImage);
      setResult(prediction);
    } catch (err) {
      Alert.alert('Erro na análise', err.message || 'Falha ao enviar imagem para a API Flask.');
    } finally {
      setLoading(false);
    }
  }

  return (
    <SafeAreaView style={styles.safe}>
      <StatusBar style="light" />
      <View style={styles.header}>
        <Text style={styles.headerTitle}>❤ CardioIA Mobile</Text>
        <Text style={styles.headerSubtitle}>Fase 4 — Classificação de Radiografias com CNN</Text>
      </View>

      <ScrollView contentContainerStyle={styles.container}>
        {/* Configuração da API Flask */}
        <View style={styles.card}>
          <Text style={styles.sectionTitle}>Conexão com Backend Flask</Text>
          <View style={styles.row}>
            <TextInput
              style={styles.input}
              value={apiUrl}
              onChangeText={setApiUrl}
              placeholder="http://192.168.0.10:5000"
              autoCapitalize="none"
              autoCorrect={false}
            />
            <TouchableOpacity style={styles.smallBtn} onPress={handleCheckServer}>
              <Text style={styles.smallBtnText}>Testar</Text>
            </TouchableOpacity>
          </View>
          {apiStatus && (
            <Text style={[styles.statusText, apiStatus === 'Offline' ? styles.textDanger : styles.textSuccess]}>
              Status: {apiStatus}
            </Text>
          )}
        </View>

        {/* Seleção de imagem */}
        <View style={styles.card}>
          <Text style={styles.sectionTitle}>1. Selecionar Radiografia de Tórax</Text>
          <View style={styles.previewBox}>
            {selectedImage ? (
              <Image source={{ uri: selectedImage.uri }} style={styles.previewImg} resizeMode="contain" />
            ) : (
              <Text style={styles.placeholderText}>Nenhuma radiografia selecionada</Text>
            )}
          </View>

          <View style={styles.row}>
            <TouchableOpacity style={[styles.btn, styles.btnOutline]} onPress={pickImageFromGallery}>
              <Text style={styles.btnOutlineText}>Galeria</Text>
            </TouchableOpacity>
            <TouchableOpacity style={[styles.btn, styles.btnOutline]} onPress={captureImageFromCamera}>
              <Text style={styles.btnOutlineText}>Câmera</Text>
            </TouchableOpacity>
          </View>

          <TouchableOpacity
            style={[styles.btn, styles.btnPrimary, (!selectedImage || loading) && styles.btnDisabled]}
            onPress={handleAnalyze}
            disabled={!selectedImage || loading}
          >
            {loading ? (
              <ActivityIndicator color="#fff" />
            ) : (
              <Text style={styles.btnPrimaryText}>Analisar com CNN</Text>
            )}
          </TouchableOpacity>
        </View>

        {/* Resultado da Classificação */}
        {result && (
          <View style={styles.card}>
            <Text style={styles.sectionTitle}>2. Resultado da Classificação</Text>

            <View
              style={[
                styles.banner,
                result.is_cardiomegaly ? styles.bannerAlert : styles.bannerOk,
              ]}
            >
              <Text style={styles.riskTag}>RISCO {result.risk_level.toUpperCase()}</Text>
              <Text style={styles.resultTitle}>{result.predicted_label_pt}</Text>
              <Text style={styles.resultMeta}>
                Classe: {result.predicted_class} | Motor: {result.inference_mode}
              </Text>
            </View>

            <View style={styles.metricsGrid}>
              <View style={styles.metricBox}>
                <Text style={styles.metricLabel}>Confiança</Text>
                <Text style={styles.metricVal}>{result.confidence_percent}%</Text>
              </View>
              <View style={styles.metricBox}>
                <Text style={styles.metricLabel}>Cardiomegalia</Text>
                <Text style={styles.metricVal}>{(result.probability_cardiomegaly * 100).toFixed(1)}%</Text>
              </View>
              <View style={styles.metricBox}>
                <Text style={styles.metricLabel}>Normal</Text>
                <Text style={styles.metricVal}>{(result.probability_normal * 100).toFixed(1)}%</Text>
              </View>
            </View>

            <View style={styles.barTrack}>
              <View
                style={[
                  styles.barFill,
                  {
                    width: `${Math.round(result.probability_cardiomegaly * 100)}%`,
                    backgroundColor: result.is_cardiomegaly ? '#d64045' : '#1f8a5b',
                  },
                ]}
              />
            </View>

            <Text style={styles.recTitle}>Orientação Simulada</Text>
            <Text style={styles.recText}>{result.recommendation}</Text>

            <View style={styles.disclaimerBox}>
              <Text style={styles.disclaimerText}>{result.disclaimer}</Text>
            </View>
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: { flex: 1, backgroundColor: '#142850' },
  header: { paddingHorizontal: 20, paddingVertical: 16, backgroundColor: '#142850' },
  headerTitle: { color: '#fff', fontSize: 22, fontWeight: '700' },
  headerSubtitle: { color: '#c7d6ee', fontSize: 13, marginTop: 2 },
  container: { backgroundColor: '#f4f7fb', padding: 16, gap: 16, flexGrow: 1 },
  card: {
    backgroundColor: '#fff',
    borderRadius: 14,
    padding: 16,
    borderWidth: 1,
    borderColor: '#dce4f0',
  },
  sectionTitle: { fontSize: 16, fontWeight: '700', color: '#142850', marginBottom: 10 },
  row: { flexDirection: 'row', gap: 10, alignItems: 'center' },
  input: {
    flex: 1,
    borderWidth: 1,
    borderColor: '#c5d3e6',
    borderRadius: 10,
    paddingHorizontal: 12,
    paddingVertical: 8,
    fontSize: 13,
    backgroundColor: '#f9fbfe',
  },
  smallBtn: {
    backgroundColor: '#142850',
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 10,
  },
  smallBtnText: { color: '#fff', fontWeight: '600', fontSize: 13 },
  statusText: { marginTop: 8, fontSize: 12, fontWeight: '600' },
  textSuccess: { color: '#1f8a5b' },
  textDanger: { color: '#d64045' },
  previewBox: {
    height: 220,
    borderRadius: 12,
    borderWidth: 1.5,
    borderStyle: 'dashed',
    borderColor: '#b9c9df',
    backgroundColor: '#f9fbfe',
    justifyContent: 'center',
    alignItems: 'center',
    marginBottom: 12,
    overflow: 'hidden',
  },
  previewImg: { width: '100%', height: '100%' },
  placeholderText: { color: '#6b7b92', fontSize: 14 },
  btn: {
    flex: 1,
    paddingVertical: 12,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
  },
  btnOutline: {
    borderWidth: 1.5,
    borderColor: '#1e6f9f',
    backgroundColor: '#eef6fc',
    marginBottom: 10,
  },
  btnOutlineText: { color: '#1e6f9f', fontWeight: '700' },
  btnPrimary: { backgroundColor: '#1e6f9f' },
  btnPrimaryText: { color: '#fff', fontWeight: '700', fontSize: 15 },
  btnDisabled: { opacity: 0.5 },
  banner: { padding: 14, borderRadius: 10, marginBottom: 12, borderLeftWidth: 5 },
  bannerAlert: { backgroundColor: '#fdecec', borderLeftColor: '#d64045' },
  bannerOk: { backgroundColor: '#e7f6ef', borderLeftColor: '#1f8a5b' },
  riskTag: { fontSize: 11, fontWeight: '800', color: '#142850', marginBottom: 3 },
  resultTitle: { fontSize: 17, fontWeight: '700', color: '#1c2536' },
  resultMeta: { fontSize: 12, color: '#5c6b80', marginTop: 2 },
  metricsGrid: { flexDirection: 'row', gap: 8, marginBottom: 12 },
  metricBox: {
    flex: 1,
    backgroundColor: '#f7f9fc',
    borderRadius: 10,
    padding: 10,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#dce4f0',
  },
  metricLabel: { fontSize: 11, color: '#5c6b80' },
  metricVal: { fontSize: 16, fontWeight: '700', color: '#142850', marginTop: 2 },
  barTrack: {
    height: 10,
    backgroundColor: '#e5edf7',
    borderRadius: 999,
    overflow: 'hidden',
    marginBottom: 12,
  },
  barFill: { height: '100%' },
  recTitle: { fontSize: 13, fontWeight: '700', color: '#142850', marginBottom: 4 },
  recText: { fontSize: 13, color: '#2e3a4e', lineHeight: 19, marginBottom: 12 },
  disclaimerBox: {
    backgroundColor: '#fff8e6',
    borderColor: '#f5dfa6',
    borderWidth: 1,
    borderRadius: 10,
    padding: 10,
  },
  disclaimerText: { fontSize: 11, color: '#6b4e16', lineHeight: 16 },
});
