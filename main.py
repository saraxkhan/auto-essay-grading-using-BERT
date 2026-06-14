import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
        attention_mask = batch['attention_mask'].to(device)
        scores = batch['score'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = loss_fn(outputs, scores)
        total_loss += loss.item()

        predictions.extend(outputs.cpu().numpy())
        true_scores.extend(scores.cpu().numpy())

    mse = mean_squared_error(true_scores, predictions)
    r2 = r2_score(true_scores, predictions)

    return total_loss / len(data_loader), mse, r2


# Training Loop
epochs = 3

for epoch in range(epochs):
    train_loss = train(model, train_loader, loss_fn, optimizer, device)
    val_loss, mse, r2 = evaluate(model, val_loader, loss_fn, device)

    print(
        f"Epoch {epoch+1}, "
        f"Train Loss: {train_loss:.4f}, "
        f"Val Loss: {val_loss:.4f}, "
        f"MSE: {mse:.4f}, "
        f"R²: {r2:.4f}"
    )


# Step 6: Test the Model
test_text = """
The essay provided insightful analysis of the topic with
well-structured arguments and supporting evidence.
"""

encoding = tokenizer.encode_plus(
    test_text,
    add_special_tokens=True,
    max_length=512,
    padding='max_length',
    truncation=True,
    return_attention_mask=True,
    return_tensors='pt'
)

input_ids = encoding['input_ids'].to(device)
attention_mask = encoding['attention_mask'].to(device)

model.eval()

with torch.no_grad():
    predicted_score = model(
        input_ids=input_ids,
        attention_mask=attention_mask
    ).item()

print(f"Predicted Score: {predicted_score:.2f}")


# Step 7: Visualize Training Performance
losses = {
    'Epoch': [1, 2, 3],
    'Train Loss': [0.30, 0.20, 0.10],
    'Val Loss': [0.35, 0.25, 0.15]
}

loss_df = pd.DataFrame(losses)

sns.lineplot(
    data=loss_df,
    x='Epoch',
    y='Train Loss',
    label='Train Loss'
)

sns.lineplot(
    data=loss_df,
    x='Epoch',
    y='Val Loss',
    label='Val Loss'
)

plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()

