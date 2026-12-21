#!/usr/bin/env python3
"""
Tepki Video Service Startup Script
"""

import sys
import os
import textwrap

# Add the project root to Python path
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, project_root)

# Initialize New Relic monitoring BEFORE importing the app
from dotenv import load_dotenv
load_dotenv()


from app.config import Settings

# Initialize New Relic if configured
APP_ENV = (os.getenv("APP_ENV") or "").strip().lower()
if APP_ENV not in Settings.ENV_DATABASES:
    raise RuntimeError(f"APP_ENV must be one of {sorted(Settings.ENV_DATABASES)}, got {APP_ENV!r}")

NEW_RELIC_LICENSE_KEY = os.getenv("NEW_RELIC_LICENSE_KEY")
NEW_RELIC_ENVIRONMENT = APP_ENV
NEW_RELIC_APP_NAME = os.getenv("NEW_RELIC_APP_NAME", "Tepki SVC")
FULL_APP_NAME = Settings.app_name_for_env(NEW_RELIC_APP_NAME, APP_ENV)

# Ensure New Relic picks up normalized values
os.environ["NEW_RELIC_ENVIRONMENT"] = NEW_RELIC_ENVIRONMENT
os.environ["NEW_RELIC_APP_NAME"] = FULL_APP_NAME

if NEW_RELIC_LICENSE_KEY:
    print("\n" + "="*60)
    print("DEBUG: New Relic Configuration")
    print("="*60)
    print(f"App Name: {FULL_APP_NAME}")
    print(f"Environment: {NEW_RELIC_ENVIRONMENT}")
    
    import newrelic.agent
    
    # Generate newrelic.ini dynamically at runtime
    config_file = os.path.join(project_root, 'newrelic_runtime.ini')
    
    # Determine the app name based on environment
    full_app_name = FULL_APP_NAME
    log_level = "info" if APP_ENV == "prod" else "debug"
    
    print(f"\n📝 Generating New Relic config: {config_file}")
    
    # Generate the configuration file
    config_content = textwrap.dedent(f"""[newrelic]
license_key = {NEW_RELIC_LICENSE_KEY}
app_name = {full_app_name}

# Expose custom session header for Insights
attributes.include = request.headers.x_session_id

monitor_mode = true
log_level = {log_level}
high_security = false

# Transaction tracer settings
transaction_tracer.enabled = true
transaction_tracer.transaction_threshold = apdex_f
transaction_tracer.record_sql = obfuscated
transaction_tracer.stack_trace_threshold = 0.5
transaction_tracer.explain_enabled = true
transaction_tracer.explain_threshold = 0.5

# Error collector settings
error_collector.enabled = true

# Browser monitoring auto-instrumentation
browser_monitoring.auto_instrument = true

# Thread profiler settings
thread_profiler.enabled = true

# Distributed tracing
distributed_tracing.enabled = true

# Span Events
span_events.enabled = true

# Application logging
application_logging.enabled = true
application_logging.forwarding.enabled = true
application_logging.forwarding.max_samples_stored = 10000
application_logging.metrics.enabled = true
application_logging.local_decorating.enabled = false
""")
    
    # Write the config file
    with open(config_file, 'w') as f:
        f.write(config_content)
    
    print(f"   ✓ Config file generated with app name: {full_app_name}")
    print("="*60 + "\n")
    
    # Now initialize New Relic
    newrelic.agent.initialize(config_file)
    
    # Get the application settings after initialization
    app_config = newrelic.agent.application_settings()
    if app_config:
        print("✓ New Relic Agent Configuration (after initialization):")
        print(f"  App Name: {app_config.get('app_name', 'N/A')}")
        print(f"  Monitor Mode: {app_config.get('monitor_mode', 'N/A')}")
        print(f"  Log Level: {app_config.get('log_level', 'N/A')}")
        print(f"  Distributed Tracing: {app_config.get('distributed_tracing.enabled', 'N/A')}")
    
    # Register the application and test connection
    print("\n🔄 Testing New Relic connection...")
    try:
        import time
        application = newrelic.agent.register_application(timeout=10.0)
        
        if application:
            # Get connection status
            app_name = application.name
            app_settings = application.settings
            
            print("✅ Successfully connected to New Relic!")
            print(f"   Application Name: {app_name}")
            
            if app_settings:
                print(f"   Monitor Mode Active: {app_settings.monitor_mode}")
                print(f"   Host: {app_settings.host}")
                print(f"   Port: {app_settings.port}")
            
            # Record a test event to verify data transmission
            newrelic.agent.record_custom_event('TestConnection', {
                'environment': NEW_RELIC_ENVIRONMENT,
                'timestamp': time.time(),
                'status': 'connected'
            })
            print("   ✓ Test event recorded - check your New Relic dashboard")
        else:
            print("⚠️  Warning: Could not register application with New Relic")
            print("   The agent will retry in the background")
    except Exception as e:
        print(f"⚠️  Warning: Could not verify New Relic connection: {e}")
        print("   The agent will continue attempting to connect in the background")
    
    print(f"\n✓ New Relic monitoring initialized - Environment: {NEW_RELIC_ENVIRONMENT}\n")
else:
    print("ℹ New Relic monitoring is not configured (NEW_RELIC_LICENSE_KEY not set)")

if __name__ == "__main__":
    import uvicorn
    from app.main import app
    from app.config import settings
    
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False, #not is_production,
        log_level="info",
        access_log=True,
        proxy_headers=True,
        forwarded_allow_ips=settings.forwarded_allow_ips,
    )
