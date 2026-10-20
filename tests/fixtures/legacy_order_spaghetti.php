<?php
/**
 * LEGACY ORDER & CLAIMS PROCESSOR (PHP 5.6 Spaghetti Test Fixture)
 * Mixes global state, deep conditional trees, inline HTML, and browser JS.
 */
session_start();
$GLOBALS['DB_CONN'] = "mysql://legacy_prod:3306/orders";
$GLOBALS['AUDIT_LOG'] = array();
$GLOBALS['TAX_SURCHARGE_RATE'] = 0.045;

function log_legacy_audit($event_code, $details) {
    $GLOBALS['AUDIT_LOG'][] = date('Y-m-d H:i:s') . " [" . $event_code . "] " . $details;
    if (isset($_SESSION['debug_mode']) && $_SESSION['debug_mode'] == 1) {
        error_log("AUDIT: " . $event_code . " - " . $details);
    }
}

// Non-local helper called deep inside the main if-else tree
function calculate_regional_tariff($region_code, $base_amount, $is_hazmat) {
    $tariff = 0.0;
    if ($region_code === 'EU_NORTH') {
        $tariff = $base_amount * 0.12;
        if ($is_hazmat) {
            $tariff += 45.00;
        }
    } elseif ($region_code === 'NA_EAST' || $region_code === 'NA_WEST') {
        $tariff = $base_amount * 0.08;
        if ($is_hazmat && $base_amount > 1000) {
            $tariff += ($base_amount * 0.03);
        }
    } else {
        $tariff = $base_amount * 0.18;
    }
    return round($tariff, 2);
}

// --- MAIN SPAGHETTI EXECUTION BLOCK ---
$action = isset($_REQUEST['act']) ? $_REQUEST['act'] : 'view';
$user_role = isset($_SESSION['user_role']) ? $_SESSION['user_role'] : 'GUEST';
$client_tier = isset($_POST['client_tier']) ? intval($_POST['client_tier']) : 0;
$order_total = isset($_POST['order_total']) ? floatval($_POST['order_total']) : 0.0;
$region = isset($_POST['region']) ? $_POST['region'] : 'ROW';
$hazmat_flag = isset($_POST['is_hazmat']) && $_POST['is_hazmat'] === 'Y' ? true : false;
$override_token = isset($_GET['ovr_tok']) ? $_GET['ovr_tok'] : '';

$final_payable = 0.0;
$approval_status = 'PENDING';
$discount_applied = 0.0;

if ($user_role !== 'GUEST' && !empty($_SESSION['uid'])) {
    log_legacy_audit('AUTH_PASS', 'User ' . $_SESSION['uid'] . ' initiated action: ' . $action);

    if ($action === 'submit_b2b_order') {
        // Branch 1: Standard B2B Order Flow
        if ($client_tier >= 3) {
            $discount_applied = $order_total * 0.15;
            $sub = $order_total - $discount_applied;
            $tariff = calculate_regional_tariff($region, $sub, $hazmat_flag);
            $final_payable = $sub + $tariff;

            if ($final_payable > 25000) {
                if ($user_role === 'SENIOR_UNDERWRITER' || $override_token === 'OVR_99_ADMIN') {
                    $approval_status = 'AUTO_APPROVED_HIGH_VAL';
                    log_legacy_audit('B2B_HIGH_APPROVE', 'Approved high value order: ' . $final_payable);
                } else {
                    $approval_status = 'HOLD_FOR_UNDERWRITER';
                    log_legacy_audit('B2B_HIGH_HOLD', 'Order exceeds 25k limit without override.');
                }
            } else {
                $approval_status = 'APPROVED';
            }
        } elseif ($client_tier == 1 || $client_tier == 2) {
            $discount_applied = ($client_tier == 2) ? ($order_total * 0.05) : 0.0;
            $sub = $order_total - $discount_applied;
            $tariff = calculate_regional_tariff($region, $sub, $hazmat_flag);
            $final_payable = $sub + $tariff + ($sub * $GLOBALS['TAX_SURCHARGE_RATE']);

            if ($hazmat_flag && $client_tier == 1) {
                $approval_status = 'REJECTED_HAZMAT_TIER1';
                log_legacy_audit('B2B_HAZMAT_REJECT', 'Tier 1 clients cannot ship hazmat.');
            } else {
                $approval_status = 'APPROVED_STANDARD';
            }
        } else {
            $approval_status = 'INVALID_TIER';
            log_legacy_audit('ERR_TIER', 'Unrecognized client tier: ' . $client_tier);
        }

    } elseif ($action === 'gov_contract_claim') {
        // Branch 2: Government Contract Special Adjudication
        $contract_id = isset($_POST['gov_contract_id']) ? $_POST['gov_contract_id'] : '';
        $clearance = isset($_SESSION['clearance_lvl']) ? intval($_SESSION['clearance_lvl']) : 0;

        if ($clearance >= 4 && strpos($contract_id, 'GOV-DEF-') === 0) {
            // Tax-exempt defense contract calculation
            $tariff = calculate_regional_tariff($region, $order_total, false);
            $final_payable = $order_total + ($tariff * 0.5); // 50% tariff cap for GOV-DEF

            if ($order_total > 100000) {
                if (!empty($_POST['escrow_verified']) && $_POST['escrow_verified'] === '1') {
                    $approval_status = 'GOV_ESCROW_CLEARED';
                    apply_legacy_ledger_lock($contract_id, $final_payable);
                } else {
                    $approval_status = 'GOV_AWAITING_ESCROW';
                }
            } else {
                $approval_status = 'GOV_FAST_TRACK_APPROVED';
                apply_legacy_ledger_lock($contract_id, $final_payable);
            }
        } else {
            $approval_status = 'GOV_CLEARANCE_DENIED';
            log_legacy_audit('SEC_VIOLATION', 'Unauthorized gov claim attempt by UID ' . $_SESSION['uid']);
        }

    } else {
        // Branch 3: Fallback Legacy Reconciliation
        $approval_status = 'MANUAL_QUEUE';
        $final_payable = $order_total * (1 + $GLOBALS['TAX_SURCHARGE_RATE']);
    }
} else {
    $approval_status = 'UNAUTHENTICATED';
    log_legacy_audit('AUTH_FAIL', 'Guest access blocked from IP ' . $_SERVER['REMOTE_ADDR']);
}
?>
<!DOCTYPE html>
<html>
<head><title>Legacy Order Portal</title></head>
<body>
    <div id="status-banner" data-status="<?php echo htmlspecialchars($approval_status); ?>">
        Order Status: <?php echo htmlspecialchars($approval_status); ?> |
        Payable: <?php echo number_format($final_payable, 2); ?>
    </div>

    <script type="text/javascript">
        // Inline Browser JS with injected PHP state
        window.LEGACY_APP_STATE = {
            uid: "<?php echo isset($_SESSION['uid']) ? addslashes($_SESSION['uid']) : 'anon'; ?>",
            approvalStatus: "<?php echo addslashes($approval_status); ?>",
            finalPayable: <?php echo floatval($final_payable); ?>,
            isHazmat: <?php echo $hazmat_flag ? 'true' : 'false'; ?>
        };

        function syncLegacyOrderToERP(forceOverride) {
            var payload = {
                uid: window.LEGACY_APP_STATE.uid,
                status: window.LEGACY_APP_STATE.approvalStatus,
                amount: window.LEGACY_APP_STATE.finalPayable,
                force: forceOverride ? 1 : 0
            };

            if (payload.status === 'HOLD_FOR_UNDERWRITER' || payload.status === 'GOV_AWAITING_ESCROW') {
                document.getElementById('status-banner').className = 'warning-locked';
                $.ajax({
                    url: '/api/v1/legacy_escalation_queue.php',
                    type: 'POST',
                    data: payload,
                    success: function(res) {
                        window.LAST_ERP_TICKET = res.ticket_id;
                    }
                });
            } else if (payload.status.indexOf('APPROVED') !== -1 || payload.status === 'GOV_ESCROW_CLEARED') {
                fetch('/api/v1/commit_invoice_ledger.php', {
                    method: 'POST',
                    body: JSON.stringify(payload)
                });
            }
        }

        if (window.LEGACY_APP_STATE.finalPayable > 0) {
            syncLegacyOrderToERP(false);
        }
    </script>
</body>
</html>
<?php
// Bottom-of-file helper function (tests out-of-order symbol resolution)
function apply_legacy_ledger_lock($contract_id, $locked_amount) {
    $GLOBALS['LAST_LOCKED_CONTRACT'] = $contract_id;
    $_SESSION['last_ledger_lock_ts'] = time();
    log_legacy_audit('LEDGER_LOCK', 'Locked ' . $locked_amount . ' for contract ' . $contract_id);
}
?>
