<?php
declare(strict_types=1);
// PIN gate. Set APP_PIN in the environment. If it is unset the site stays locked.
// Include at the top of every PHP entry point, before any output.

function pin_gate(bool $json): void {
    $pin = (string)(getenv('APP_PIN') ?: '');
    $token = $pin === '' ? '' : hash_hmac('sha256', 'pin-auth-v1', $pin);
    $cookie = $_COOKIE['pc_pin_auth'] ?? '';
    if ($token !== '' && is_string($cookie) && hash_equals($token, $cookie)) {
        return;
    }
    $error = '';
    $lockFile = sys_get_temp_dir() . '/pin_' . hash('sha256', $_SERVER['REMOTE_ADDR'] ?? '') . '.json';
    $state = is_file($lockFile) ? (json_decode((string)file_get_contents($lockFile), true) ?: []) : [];
    $locked = ($state['until'] ?? 0) > time();

    if (!$json && ($_SERVER['REQUEST_METHOD'] ?? '') === 'POST' && isset($_POST['pin'])) {
        if ($pin === '') {
            $error = 'Access is not configured yet.';
        } elseif ($locked) {
            $error = 'Too many attempts. Try again in a few minutes.';
        } elseif (is_string($_POST['pin']) && hash_equals($pin, $_POST['pin'])) {
            @unlink($lockFile);
            setcookie('pc_pin_auth', $token, [
                'expires' => time() + 30 * 86400, 'path' => '/', 'httponly' => true,
                'samesite' => 'Lax',
                'secure' => ($_SERVER['HTTP_X_FORWARDED_PROTO'] ?? '') === 'https',
            ]);
            header('Location: ' . strtok($_SERVER['REQUEST_URI'] ?? '/', '?'));
            exit;
        } else {
            $fails = (int)($state['fails'] ?? 0) + 1;
            $new = ['fails' => $fails, 'until' => $fails >= 5 ? time() + 600 : 0];
            if ($fails >= 5) { $new['fails'] = 0; }
            @file_put_contents($lockFile, json_encode($new));
            usleep(500000);
            $error = 'Incorrect PIN.';
        }
    }

    http_response_code(401);
    if ($json) {
        header('Content-Type: application/json; charset=utf-8');
        header('Cache-Control: no-store');
        echo json_encode(['error' => ['message' => 'PIN required. Reload the page and enter the PIN.']]);
        exit;
    }
    header('Content-Type: text/html; charset=utf-8');
    header('Cache-Control: no-store');
    header("Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; frame-ancestors 'none'");
    $msg = htmlspecialchars($error, ENT_QUOTES);
    echo <<<HTML
<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Enter PIN</title>
<style>body{font-family:system-ui,sans-serif;background:#f4f5f7;display:grid;place-items:center;min-height:100vh;margin:0}
form{background:#fff;padding:32px;border-radius:12px;box-shadow:0 2px 12px #0002;width:280px;display:grid;gap:14px}
h1{font-size:20px;margin:0}input,button{font-size:18px;padding:10px;border-radius:8px;border:1px solid #bbb}
input{letter-spacing:.3em;text-align:center}button{background:#1f5eff;color:#fff;border:0;cursor:pointer}.e{color:#c00;font-size:14px;min-height:18px}</style></head>
<body><form method="post"><h1>PC build finder</h1><label for="p">Enter the PIN to continue</label>
<input id="p" name="pin" type="password" inputmode="numeric" autocomplete="off" autofocus required>
<div class="e">{$msg}</div><button type="submit">Unlock</button></form></body></html>
HTML;
    exit;
}
