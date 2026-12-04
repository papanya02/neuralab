import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "./components/Layout";
import { OverviewPage } from "./pages/Overview";
import { PlaygroundPage } from "./pages/Playground";
import { TrainingPage } from "./pages/Training";
import { NetworkEditorPage } from "./pages/NetworkEditor";
import { CnnExplorerPage } from "./pages/CNNExplorer";
import { InspectorPage } from "./pages/Inspector";
import { DatasetsPage } from "./pages/Datasets";
import { ModelsPage } from "./pages/Models";
import { ExperimentsPage } from "./pages/Experiments";
import { SettingsPage } from "./pages/Settings";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<OverviewPage />} />
          <Route path="playground" element={<PlaygroundPage />} />
          <Route path="training" element={<TrainingPage />} />
          <Route path="network-editor" element={<NetworkEditorPage />} />
          <Route path="cnn-explorer" element={<CnnExplorerPage />} />
          <Route path="inspector" element={<InspectorPage />} />
          <Route path="datasets" element={<DatasetsPage />} />
          <Route path="models" element={<ModelsPage />} />
          <Route path="experiments" element={<ExperimentsPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
