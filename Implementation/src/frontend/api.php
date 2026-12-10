<?php
declare(strict_types=1);
require __DIR__ . '/pin_gate.php';
pin_gate(true);
header('Content-Type: application/json; charset=utf-8');
header('Cache-Control: no-store');
header('X-Content-Type-Options: nosniff');

function fail_response(int $status, string $message): never {
    http_response_code($status);
    echo json_encode(['error' => ['message' => $message]], JSON_UNESCAPED_UNICODE);
    exit;
}

$routes = [
    'health' => ['/api/health', 'GET'],
    'model' => ['/api/model', 'GET'],
    'example' => ['/api/example', 'GET'],
    'catalog' => ['/api/catalog', 'GET'],
    'specifications_stats' => ['/api/specifications/stats', 'GET'],
    'specifications' => ['/api/specifications', 'GET'],
    'search' => ['/api/search', 'GET'],
    'predict' => ['/api/predict', 'POST'],
    'pool_plan' => ['/api/candidate-pools/plan', 'POST'],
    'pool_create' => ['/api/candidate-pools', 'POST'],
    'pool_status' => ['/api/candidate-pools/{pool_id}', 'GET'],
    'pool_recollect' => ['/api/candidate-pools/{pool_id}/recollection', 'POST'],
    'pool_refresh' => ['/api/candidate-pools/{pool_id}/refresh', 'POST'],
    'pool_cancel' => ['/api/candidate-pools/{pool_id}/cancel', 'POST'],
    'pool_optimize' => ['/api/candidate-pools/{pool_id}/optimization', 'POST'],
    'pool_optimization_status' => ['/api/candidate-pools/{pool_id}/optimization/status', 'GET'],
    'pool_optimization_result' => ['/api/candidate-pools/{pool_id}/optimization', 'GET'],
];
$action = $_GET['action'] ?? '';
if (!is_string($action) || !isset($routes[$action])) {
    fail_response(404, 'Unknown API action.');
}
[$path, $method] = $routes[$action];
if (in_array($action, ['pool_status', 'pool_recollect', 'pool_refresh', 'pool_cancel', 'pool_optimize', 'pool_optimization_status', 'pool_optimization_result'], true)) {
    $poolId = $_GET['pool_id'] ?? '';
    if (!is_string($poolId) || !preg_match('/^pool_[0-9]{8}_[0-9a-f]{16}$/', $poolId)) {
        fail_response(422, 'Invalid candidate-pool ID.');
    }
    $path = str_replace('{pool_id}', rawurlencode($poolId), $path);
}
if ($_SERVER['REQUEST_METHOD'] !== $method) {
    header('Allow: ' . $method);
    fail_response(405, 'This action does not support that request method.');
}
$backend = rtrim(getenv('PREDICTION_API_URL') ?: 'http://127.0.0.1:8000', '/');
$parsed = parse_url($backend);
// PREDICTION_API_URL is server-side configuration, never user input. Local
// development uses localhost HTTP; hosted deployments use an HTTPS backend
// such as Railway. Reject credentials, query strings, and non-HTTP(S) URLs.
$scheme = strtolower((string)($parsed['scheme'] ?? ''));
$host = strtolower((string)($parsed['host'] ?? ''));
$is_local_http = $scheme === 'http' && in_array($host, ['127.0.0.1', 'localhost', '::1'], true);
$is_hosted_https = $scheme === 'https' && $host !== '';
if (!$parsed || (!$is_local_http && !$is_hosted_https) ||
    isset($parsed['user']) || isset($parsed['pass']) || isset($parsed['query']) || isset($parsed['fragment'])) {
    fail_response(503, 'The prediction API connection is not configured correctly.');
}
$parameters = [];
foreach (['component', 'q', 'country', 'limit'] as $key) {
    if (isset($_GET[$key]) && is_string($_GET[$key])) {
        $parameters[$key] = $_GET[$key];
    }
}
$url = $backend . $path . ($parameters ? '?' . http_build_query($parameters, '', '&', PHP_QUERY_RFC3986) : '');
if ((int)($_SERVER['CONTENT_LENGTH'] ?? 0) > 262144) {
    fail_response(413, 'The build request is too large.');
}
$body = $method === 'POST' ? file_get_contents('php://input', false, null, 0, 262145) : '';
if ($body !== false && strlen($body) > 262144) {
    fail_response(413, 'The build request is too large.');
}
$requestHeaders = "Accept: application/json\r\nContent-Type: application/json\r\nConnection: close\r\n";
$requestKey = $_SERVER['HTTP_IDEMPOTENCY_KEY'] ?? '';
if ($requestKey !== '') {
    if (!is_string($requestKey) || !preg_match('/^[A-Za-z0-9._-]{8,128}$/', $requestKey)) {
        fail_response(422, 'Invalid Idempotency-Key.');
    }
    $requestHeaders .= "Idempotency-Key: " . $requestKey . "\r\n";
}
$context = stream_context_create(['http' => [
    'method' => $method,
    'header' => $requestHeaders,
    'content' => $body ?: '',
    'timeout' => 35,
    'ignore_errors' => true,
    'follow_location' => 0,
]]);
$response = @file_get_contents($url, false, $context);
if ($response === false) {
    fail_response(503, 'The prediction service is unavailable. Check the backend deployment and try again.');
}
$status = 502;
foreach ($http_response_header ?? [] as $line) {
    if (preg_match('/^HTTP\/\S+\s+(\d{3})/', $line, $matches)) {
        $status = (int)$matches[1];
        break;
    }
}
json_decode($response);
if (json_last_error() !== JSON_ERROR_NONE) {
    fail_response(502, 'The prediction service returned an invalid response.');
}
http_response_code($status);
echo $response;
