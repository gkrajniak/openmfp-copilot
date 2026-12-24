import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'
import { isEmbedded } from './embedded'

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App embedded={isEmbedded(window.location.search)} />
  </StrictMode>,
)
