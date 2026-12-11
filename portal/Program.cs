using BankNoteAI.Portal.Components;

var builder = WebApplication.CreateBuilder(args);
var localConfig = Environment.GetEnvironmentVariable("BNAI_PORTAL_LOCAL_CONFIG");
if (builder.Environment.IsDevelopment() && !string.IsNullOrWhiteSpace(localConfig))
    builder.Configuration.AddJsonFile(localConfig, optional: false, reloadOnChange: true);
builder.Services.AddScoped<BankNoteAI.Portal.ApiSession>();
builder.Services.AddSingleton<BankNoteAI.Portal.TestingAccess>();

// Add services to the container.
builder.Services.AddRazorComponents()
    .AddInteractiveServerComponents();

var app = builder.Build();
app.Use(async (context, next) => {
    if (context.Request.Path == "/") context.Response.Headers.CacheControl = "no-store";
    await next();
});

// Configure the HTTP request pipeline.
if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler("/Error", createScopeForErrors: true);
}
app.UseStatusCodePagesWithReExecute("/not-found", createScopeForStatusCodePages: true);
app.UseAntiforgery();

app.MapStaticAssets();
app.MapRazorComponents<App>()
    .AddInteractiveServerRenderMode();

app.Run();
