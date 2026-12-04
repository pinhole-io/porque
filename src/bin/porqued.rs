//! Porque HTTP service entrypoint.

use std::net::SocketAddr;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use porque::app::AppState;
use porque::config::PorqueConfig;
use porque::transport::http;
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_rustls::server::TlsStream;
use tokio_rustls::TlsAcceptor;
use tracing_subscriber::EnvFilter;

const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const TLS_ACCEPT_QUEUE: usize = 64;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::from_default_env().add_directive("porque=info".parse()?))
        .init();

    let config = PorqueConfig::from_env()?;
    config.ensure_public_bind_has_token()?;
    let bind = config.bind_addr.clone();
    let bind_addr: SocketAddr = bind.parse()?;
    let tls_paths = match (&config.tls_cert_path, &config.tls_key_path) {
        (Some(cert), Some(key)) => Some((cert.clone(), key.clone())),
        _ => None,
    };

    let state = Arc::new(AppState::build(config).await?);
    let app = http::router(state);

    let listener = TcpListener::bind(&bind_addr).await?;
    if let Some((cert_path, key_path)) = tls_paths {
        let server_config = build_tls_server_config(&cert_path, &key_path)?;
        let tls_listener = TlsListener::new(listener, TlsAcceptor::from(server_config));
        tracing::info!(%bind, "porqued TLS listening");
        axum::serve(tls_listener, app).await?;
    } else {
        if !bind_addr.ip().is_loopback() {
            tracing::warn!(
                %bind,
                "porqued listening on non-loopback address without TLS; set PORQUE_TLS_CERT and PORQUE_TLS_KEY"
            );
        }
        tracing::info!(%bind, "porqued listening");
        axum::serve(listener, app).await?;
    }
    Ok(())
}

fn build_tls_server_config(
    cert_path: &Path,
    key_path: &Path,
) -> Result<Arc<rustls::ServerConfig>, Box<dyn std::error::Error>> {
    let certs: Vec<CertificateDer<'static>> =
        CertificateDer::pem_file_iter(cert_path)?.collect::<Result<Vec<_>, _>>()?;
    if certs.is_empty() {
        return Err(format!("no certificates found in {}", cert_path.display()).into());
    }
    let key = PrivateKeyDer::from_pem_file(key_path)?;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut config = rustls::ServerConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()?
        .with_no_client_auth()
        .with_single_cert(certs, key)?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

struct TlsListener {
    local_addr: SocketAddr,
    rx: mpsc::Receiver<(TlsStream<TcpStream>, SocketAddr)>,
}

impl TlsListener {
    fn new(tcp: TcpListener, acceptor: TlsAcceptor) -> Self {
        let local_addr = tcp
            .local_addr()
            .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 0)));
        let (tx, rx) = mpsc::channel(TLS_ACCEPT_QUEUE);
        tokio::spawn(async move {
            loop {
                match tcp.accept().await {
                    Ok((stream, peer_addr)) => {
                        let acceptor = acceptor.clone();
                        let tx = tx.clone();
                        tokio::spawn(async move {
                            match tokio::time::timeout(
                                TLS_HANDSHAKE_TIMEOUT,
                                acceptor.accept(stream),
                            )
                            .await
                            {
                                Ok(Ok(tls_stream)) => {
                                    let _ = tx.send((tls_stream, peer_addr)).await;
                                }
                                Ok(Err(err)) => {
                                    tracing::debug!(%peer_addr, %err, "porqued TLS handshake failed");
                                }
                                Err(_) => {
                                    tracing::debug!(%peer_addr, "porqued TLS handshake timed out");
                                }
                            }
                        });
                    }
                    Err(err) => {
                        tracing::warn!(%err, "porqued TCP accept error");
                        tokio::time::sleep(Duration::from_secs(1)).await;
                    }
                }
            }
        });
        Self { local_addr, rx }
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = TlsStream<TcpStream>;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(conn) => conn,
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> std::io::Result<Self::Addr> {
        Ok(self.local_addr)
    }
}
